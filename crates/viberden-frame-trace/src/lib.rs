#![forbid(unsafe_code)]

//! Frame trace: what every pipeline thread did, event by event, during one window of a run.
//!
//! The command-line program opens one window with [`arm`]. While the window is open, the points
//! placed in the guest cores, the GPU stages and the coherence gate append one fixed-size event
//! each to a buffer that belongs to the calling thread. After the window every thread hands its
//! buffer to the trace's own thread, which writes one file per thread for
//! `tools/frame-trace/frame_trace.py` to read.
//!
//! The recorder belongs to the process, not to a session: it holds no fact about the guest and no
//! session reads it, so a run behaves the same with and without it. Handing a recorder through
//! the gate, the kernel and the stage loops instead would put a diagnostic in the signatures of
//! six crates. What would overturn this: a host that runs two sessions in one process, where one
//! window and one "not a benchmark" mark for all of them stop being enough.
//!
//! What it costs. Never armed, before the window, or once every thread handed its events over:
//! one relaxed atomic load at each point. Inside the window: one clock read and one push for each
//! event, about 40 ns, so a stage that runs tens of thousands of operations per frame gets a few
//! percent slower while the window is open (Ocarina, 2026-12: 35 thousand Data operations, frame
//! 49-50 ms to 53-55 ms). Times read from a trace are upper bounds for classes of many small
//! operations. No thread that records touches the disk, and a buffer grows in pieces that are
//! never moved.

use std::cell::RefCell;
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAGIC: [u8; 8] = *b"VRFTRACE";
const VERSION: u32 = 1;
/// Longest text that a file may hold in one piece; a damaged file must not ask for more.
const MAX_TEXT_LEN: u32 = 4096;
/// Most kinds, and most labels, that a file may name; a damaged file must not ask for more.
const MAX_NAMES: u32 = 65_536;
/// Events in one piece of a thread's buffer. A full piece stays where it is and the next events
/// go to a new one, so no span ever holds the copy of a grown buffer.
const CHUNK_EVENTS: usize = 65_536;
/// Bytes that the writer gathers before it hands them to the system.
const WRITE_BUFFER_BYTES: usize = 1_048_576;
/// Bits of a [`slow_value`] that hold the time.
const SLOW_NS_BITS: u32 = 40;
const SLOW_NS_MAX: u64 = (1 << SLOW_NS_BITS) - 1;
const SLOW_TAG_MAX: u32 = (1 << 24) - 1;

/// What a [`GuestRun`] writes in place of a call number when the run ended for another reason.
pub const NOT_A_CALL: u32 = 0x1000;

// The state only moves forward: OFF, then BEFORE or INSIDE, and from BEFORE either INSIDE or
// NOT_OPENED; INSIDE, AFTER, DONE.
const OFF: u8 = 0;
const BEFORE: u8 = 1;
const INSIDE: u8 = 2;
/// The window is over and some thread still holds events.
const AFTER: u8 = 3;
/// The window is over and every thread handed its events over.
const DONE: u8 = 4;
/// The window was closed before it opened.
const NOT_OPENED: u8 = 5;

static STATE: AtomicU8 = AtomicU8::new(OFF);
static SHARED: OnceLock<Shared> = OnceLock::new();
/// Threads that hold events not yet handed over. Its lock orders a thread's first event against
/// the end of the closing, so that the closing never ends with a thread still holding one.
static HOLDERS: Mutex<u32> = Mutex::new(0);
static FILES: AtomicU32 = AtomicU32::new(0);
static EVENTS: AtomicU64 = AtomicU64::new(0);
static WRITE_ERRORS: AtomicU32 = AtomicU32::new(0);
static FIRST_WRITE_ERROR: OnceLock<String> = OnceLock::new();

struct Shared {
    epoch: Instant,
    run: u64,
    config: Config,
    to_writer: Sender<ToWriter>,
}

enum ToWriter {
    Events(Handed),
    /// Answered once everything sent before it is in its file.
    Written(SyncSender<()>),
}

/// What one thread recorded, on its way to a file.
struct Handed {
    thread: String,
    labels: Vec<&'static str>,
    events: Events,
}

macro_rules! kinds {
    ($($(#[$doc:meta])* $name:ident = $id:literal => $text:literal,)*) => {
        /// What an event tells. Its number goes to the file, and the file's header names it.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(u16)]
        pub enum Kind {
            $($(#[$doc])* $name = $id,)*
        }

        impl Kind {
            /// Every kind, in the order of the file's header.
            pub const ALL: &'static [Self] = &[$(Self::$name,)*];

            /// The name that the file's header gives this kind.
            #[must_use]
            pub const fn name(self) -> &'static str {
                match self {
                    $(Self::$name => $text,)*
                }
            }
        }
    };
}

kinds! {
    /// Span: a stage waits for work from the stage before it.
    Idle = 1 => "idle",
    /// Span: one operation of a stage; the value is the label of its kind.
    Op = 2 => "op",
    /// Span: a stage waits until a later stage has passed the sequence number in the value.
    WaitStage = 3 => "wait_stage",
    /// Span: a stage brings GPU-written bytes back to guest memory.
    Landing = 4 => "landing",
    /// Span: a stage reads GPU-written storage buffers back.
    SsboReadback = 5 => "ssbo_readback",
    /// Span: a thread waits for the GPU to reach the fence value.
    GpuWait = 6 => "gpu_wait",
    /// Point: a command buffer starts on its way to the GPU; the value is the fence number of the
    /// submit before it.
    VkSubmit = 7 => "vk_submit",
    /// Point: a frame was handed to the swapchain.
    Present = 8 => "present",
    /// Point: the guest handed one submit to the GPU front; the value counts the submits handed
    /// over, and [`Kind::FrontTake`] carries the same number.
    GuestSubmit = 9 => "guest_submit",
    /// Point: the front starts the commands of one submit; the value is the sequence number of the
    /// last operation emitted before them.
    FrontSubmit = 10 => "front_submit",
    /// Point: the Data stage finished a batch; the value is its last sequence number.
    DataBatchEnd = 11 => "data_batch_end",
    /// Point: the stage that the front waits for finished a batch (the Image stage, or the one
    /// back stage when the two are not split); the value is its last sequence number.
    BackBatchEnd = 12 => "back_batch_end",
    /// Point of [`slow`]: a wait for the coherence gate.
    GateWait = 13 => "gate_wait",
    /// Point of [`slow`]: a hold of the coherence gate; the tag is the line that took it.
    GateHold = 14 => "gate_hold",
    /// Span: a guest core runs the guest thread whose id is the value.
    GuestRun = 15 => "guest_run",
    /// Point of [`GuestRun::halt`]: why a guest run ended; thread id in the high half, the call's
    /// number or [`NOT_A_CALL`] in the low half. It carries the time of the run's end.
    GuestHalt = 16 => "guest_halt",
    /// Point of [`GuestRun::halt`]: first argument register of the call that ended the run, which
    /// for a sleep is the time asked for.
    GuestCallArg = 17 => "guest_call_arg",
    /// Point: the syncpoint whose id is the value was incremented.
    Syncpoint = 18 => "syncpoint",
    /// Span: a guest core lands GPU-written bytes on a fault; the value is the page.
    CpuLanding = 19 => "cpu_landing",
    /// Point: the front takes one guest submit from its queue; the value is the number that
    /// [`Kind::GuestSubmit`] gave it.
    FrontTake = 20 => "front_take",
}

impl Kind {
    /// The number that the file holds for this kind.
    #[must_use]
    pub const fn id(self) -> u16 {
        self as u16
    }
}

/// How an event stands in time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// One instant.
    Point,
    /// Start of a span.
    Begin,
    /// End of the span that the same thread started last and has not ended.
    End,
    /// Start of a span whose value is an index into the file's labels.
    BeginLabelled,
}

impl Phase {
    const fn code(self) -> u64 {
        match self {
            Self::Point => 0,
            Self::Begin => 1,
            Self::End => 2,
            Self::BeginLabelled => 3,
        }
    }

    const fn from_code(code: u64) -> Option<Self> {
        match code {
            0 => Some(Self::Point),
            1 => Some(Self::Begin),
            2 => Some(Self::End),
            3 => Some(Self::BeginLabelled),
            _ => None,
        }
    }
}

/// One event as [`read`] gives it back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Event {
    /// Nanoseconds since [`arm`], on the clock that all threads share.
    pub t_ns: u64,
    pub phase: Phase,
    /// [`Kind::id`] of the event.
    pub kind: u16,
    pub value: u64,
}

/// The file of one thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThreadTrace {
    /// What [`run`] gave in the process that wrote the file.
    pub run: u64,
    pub thread: String,
    /// Number and name of every kind that the writer knew.
    pub kinds: Vec<(u16, String)>,
    pub labels: Vec<String>,
    pub events: Vec<Event>,
}

/// When the window opens, how long it stays open and where the files go.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// Time from [`arm`] to the start of the window.
    pub start: Duration,
    pub length: Duration,
    /// Directory that receives one file per thread; it is created when missing.
    pub dir: PathBuf,
}

/// Why [`arm`] opened no window.
#[derive(Debug)]
pub enum ArmError {
    /// The process has one window, and it was asked for already.
    AlreadyArmed,
    Dir(io::Error),
    Thread(io::Error),
}

impl fmt::Display for ArmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyArmed => f.write_str("the frame trace of this process was armed already"),
            Self::Dir(err) => write!(f, "cannot create the frame trace directory: {err}"),
            Self::Thread(err) => write!(f, "cannot start the frame trace thread: {err}"),
        }
    }
}

impl std::error::Error for ArmError {}

/// Where the window of the process stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    NeverArmed,
    /// Armed; the window has not opened yet.
    Waiting,
    Recording,
    /// The window is over and some thread has not handed its events over yet.
    Closing,
    /// The window is over and every thread that recorded handed its events over.
    Closed,
    /// The window was closed before it opened, so there is nothing to write.
    NeverOpened,
}

/// What the trace wrote so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    pub state: State,
    pub files: u32,
    /// Events in the files written.
    pub events: u64,
    /// Threads whose events were lost on the way to a file; [`first_write_error`] says why.
    pub write_errors: u32,
}

/// Opens the one window of the process. With a `start` of zero it is open when this returns.
pub fn arm(config: Config) -> Result<(), ArmError> {
    std::fs::create_dir_all(&config.dir).map_err(ArmError::Dir)?;
    let (start, length) = (config.start, config.length);
    let (to_writer, from_threads) = mpsc::channel();
    let shared = Shared {
        epoch: Instant::now(),
        run: wall_clock_ms(),
        config,
        to_writer,
    };
    SHARED.set(shared).map_err(|_| ArmError::AlreadyArmed)?;
    let first = if start.is_zero() { INSIDE } else { BEFORE };
    STATE.store(first, Ordering::Release);
    let writer = std::thread::Builder::new()
        .name(String::from("viberden-frame-trace"))
        .spawn(move || keep_window_and_write(&from_threads, start, length));
    match writer {
        Ok(_) => Ok(()),
        Err(err) => {
            // Nobody would close the window or write what it gathers.
            close_window();
            Err(ArmError::Thread(err))
        }
    }
}

fn wall_clock_ms() -> u64 {
    (SystemTime::now().duration_since(UNIX_EPOCH)).map_or(0, |since| {
        u64::try_from(since.as_millis()).unwrap_or(u64::MAX)
    })
}

/// Closes the window now and returns once every buffer handed over so far is in its file. The
/// calling thread hands its own over here, or at the end of the span it is in; other threads hand
/// theirs over at their next point or when they end.
pub fn finish() {
    close_window();
    hand_over_if_idle();
    wait_for_writer();
}

/// The window that [`arm`] opened in this process, if any.
#[must_use]
pub fn armed() -> Option<&'static Config> {
    SHARED.get().map(|shared| &shared.config)
}

/// What every file of this process carries to tell its run from another's in the same directory:
/// milliseconds since the Unix epoch when [`arm`] ran.
#[must_use]
pub fn run() -> Option<u64> {
    SHARED.get().map(|shared| shared.run)
}

/// What the trace wrote so far. Right after [`finish`] it counts every buffer handed over, and
/// [`State::Closed`] is reached only with every one of them written or counted as an error.
#[must_use]
pub fn stats() -> Stats {
    Stats {
        state: match STATE.load(Ordering::Acquire) {
            BEFORE => State::Waiting,
            INSIDE => State::Recording,
            AFTER => State::Closing,
            DONE => State::Closed,
            NOT_OPENED => State::NeverOpened,
            _ => State::NeverArmed,
        },
        files: FILES.load(Ordering::Acquire),
        events: EVENTS.load(Ordering::Acquire),
        write_errors: WRITE_ERRORS.load(Ordering::Acquire),
    }
}

/// Why the first of [`Stats::write_errors`] happened.
#[must_use]
pub fn first_write_error() -> Option<&'static str> {
    FIRST_WRITE_ERROR.get().map(String::as_str)
}

/// Whether the window is open. For a point whose value costs something to compute. It is a site
/// like any other: after the window, a thread that is between spans hands over here what it holds.
#[inline]
#[must_use]
pub fn is_recording() -> bool {
    records_now()
}

/// Whether the window is open, and nothing else.
#[inline]
fn window_is_open() -> bool {
    // Relaxed, and a value from just before a change is tolerated: the thread then records, or
    // skips, the one event it is at, so an edge of the window moves by one event.
    STATE.load(Ordering::Relaxed) == INSIDE
}

/// Records one instant.
#[inline]
pub fn point(kind: Kind, value: u64) {
    if records_now() {
        record(Phase::Point, kind, value);
    }
}

/// Whether the caller records. After the window, this is also where a thread that is between
/// spans hands over what it holds.
#[inline]
fn records_now() -> bool {
    // Relaxed, as in `window_is_open`. A thread that misses the close here records one more event
    // and hands everything over at its next point.
    match STATE.load(Ordering::Relaxed) {
        INSIDE => true,
        AFTER => {
            hand_over_if_idle();
            false
        }
        _ => false,
    }
}

/// Packs the guest thread's id (its low 32 bits) above the reason its run ended.
#[must_use]
pub fn halt_value(thread_id: u64, reason: u32) -> u64 {
    // The two parts share no bit, so adding them joins them.
    thread_id.wrapping_shl(32).wrapping_add(u64::from(reason))
}

/// Records a span from now until the returned value is dropped.
#[inline]
#[must_use = "the span ends when this value is dropped"]
pub fn span(kind: Kind, value: u64) -> Span {
    if records_now() {
        begin(kind, Some(value), "");
        Span(Some(kind), PhantomData)
    } else {
        Span(None, PhantomData)
    }
}

/// Records a span whose value is `label`, which the file keeps as text.
#[inline]
#[must_use = "the span ends when this value is dropped"]
pub fn labelled(kind: Kind, label: &'static str) -> Span {
    if records_now() {
        begin(kind, None, label);
        Span(Some(kind), PhantomData)
    } else {
        Span(None, PhantomData)
    }
}

/// Records the run of the guest thread `thread_id` as a [`Kind::GuestRun`] span, from now until
/// [`GuestRun::halt`] or until the returned value is dropped.
#[inline]
#[must_use = "the run ends when this value is dropped"]
pub fn guest_run(thread_id: u64) -> GuestRun {
    GuestRun {
        thread_id,
        span: span(Kind::GuestRun, thread_id),
    }
}

/// Records one point when the returned value is dropped, if it lived longer than `min_ns`. The
/// point's value is [`slow_value`] of `tag` and of the time it lived.
#[inline]
#[must_use = "the time runs until this value is dropped"]
pub fn slow(kind: Kind, tag: u32, min_ns: u64) -> Slow {
    Slow {
        started: if records_now() {
            SHARED.get().map(now)
        } else {
            None
        },
        kind,
        tag,
        min_ns,
        on_its_thread: PhantomData,
    }
}

/// A span of [`span`] or [`labelled`] that ends when dropped. It stays on its thread: the end
/// goes into the buffer of the thread that drops it.
#[derive(Debug)]
pub struct Span(Option<Kind>, OnItsThread);

/// Keeps a guard from being sent to another thread.
type OnItsThread = PhantomData<*const ()>;

impl Drop for Span {
    #[inline]
    fn drop(&mut self) {
        if let Some(kind) = self.0 {
            end(kind);
        }
    }
}

/// A guest run of [`guest_run`].
#[derive(Debug)]
pub struct GuestRun {
    thread_id: u64,
    span: Span,
}

impl GuestRun {
    /// Ends the run and records why it ended: [`Kind::GuestHalt`], and for a call also
    /// [`Kind::GuestCallArg`] with what `first_arg` gives. The clock is read before `first_arg`
    /// runs, so its cost stays out of the run, and a run that was not recorded gets no reason.
    #[inline]
    pub fn halt(mut self, call: Option<u32>, first_arg: impl FnOnce() -> u64) {
        if self.span.0.take().is_none() {
            return;
        }
        let Some(shared) = SHARED.get() else {
            return;
        };
        let t_ns = now(shared);
        let arg = call.map(|_| first_arg());
        let reason = halt_value(self.thread_id, call.unwrap_or(NOT_A_CALL));
        with_buf(|buf| {
            // A buffer handed over in between has no start for this end.
            if buf.open == 0 {
                return;
            }
            buf.push(t_ns, Phase::Point, Kind::GuestHalt, reason);
            if let Some(arg) = arg {
                buf.push(t_ns, Phase::Point, Kind::GuestCallArg, arg);
            }
            buf.push(t_ns, Phase::End, Kind::GuestRun, 0);
            buf.close_one();
        });
    }
}

/// A running time of [`slow`].
#[derive(Debug)]
pub struct Slow {
    started: Option<u64>,
    kind: Kind,
    tag: u32,
    min_ns: u64,
    on_its_thread: OnItsThread,
}

impl Slow {
    /// Ends this time and starts one of `kind` with the same tag at the same instant, so that the
    /// two cost one clock read between them.
    #[inline]
    #[must_use = "the time runs until this value is dropped"]
    pub fn then(mut self, kind: Kind, min_ns: u64) -> Self {
        let started = (self.started.take()).and_then(|started| self.note(started));
        Self {
            started,
            kind,
            tag: self.tag,
            min_ns,
            on_its_thread: PhantomData,
        }
    }

    /// Records the time since `started` if it was long, and gives the instant it ended at. A time
    /// that outlives the window is dropped with it, like a span that never began.
    fn note(&self, started: u64) -> Option<u64> {
        if !window_is_open() {
            return None;
        }
        let t_ns = now(SHARED.get()?);
        let ns = t_ns.saturating_sub(started);
        if lasted_over(ns, self.min_ns) {
            let (kind, value) = (self.kind, slow_value(self.tag, ns));
            with_buf(|buf| buf.push(t_ns, Phase::Point, kind, value));
        }
        Some(t_ns)
    }
}

impl Drop for Slow {
    #[inline]
    fn drop(&mut self) {
        if let Some(started) = self.started {
            let _ = self.note(started);
        }
    }
}

/// Packs the tag (24 bits) above the time (40 bits, which caps it near 18 minutes).
#[must_use]
pub fn slow_value(tag: u32, ns: u64) -> u64 {
    // The two parts share no bit, so adding them joins them.
    u64::from(tag.min(SLOW_TAG_MAX))
        .wrapping_shl(SLOW_NS_BITS)
        .wrapping_add(ns.min(SLOW_NS_MAX))
}

/// The tag and the nanoseconds of a [`slow_value`].
#[must_use]
pub fn split_slow_value(value: u64) -> (u32, u64) {
    let tag = u32::try_from(value.wrapping_shr(SLOW_NS_BITS)).unwrap_or(SLOW_TAG_MAX);
    (tag, value & SLOW_NS_MAX)
}

const fn lasted_over(ns: u64, min_ns: u64) -> bool {
    ns > min_ns
}

fn now(shared: &Shared) -> u64 {
    u64::try_from(shared.epoch.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

fn holders() -> MutexGuard<'static, u32> {
    // The count is a plain number: whoever panicked while holding the lock left it whole.
    HOLDERS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Counts the caller as a thread that holds events, unless the closing already ended; then its
/// event has no file to go to and is not kept. The count is of buffers that are not in a file yet:
/// one stays counted on its way to the writer, which takes it off once the file is written.
fn becomes_holder() -> bool {
    let mut holders = holders();
    if matches!(STATE.load(Ordering::Acquire), INSIDE | AFTER) {
        *holders = holders.saturating_add(1);
        true
    } else {
        false
    }
}

fn close_window() {
    // A window that has not opened first: the state only moves forward, so if the window opens
    // between the two steps, the second one still closes it.
    if STATE
        .compare_exchange(BEFORE, NOT_OPENED, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        let _ = STATE.compare_exchange(INSIDE, AFTER, Ordering::AcqRel, Ordering::Relaxed);
    }
    settle(*holders());
}

/// Ends the closing once no buffer is left outside a file, so that later points cost one load
/// again. The caller holds the lock of [`HOLDERS`], whose count it passes.
fn settle(holders: u32) {
    if holders == 0 {
        let _ = STATE.compare_exchange(AFTER, DONE, Ordering::AcqRel, Ordering::Relaxed);
    }
}

/// One buffer went into its file, or was lost on the way and counted as an error.
fn one_buffer_less() {
    let mut holders = holders();
    *holders = holders.saturating_sub(1);
    settle(*holders);
}

fn record(phase: Phase, kind: Kind, value: u64) {
    let Some(shared) = SHARED.get() else {
        return;
    };
    let t_ns = now(shared);
    with_buf(|buf| buf.push(t_ns, phase, kind, value));
}

fn begin(kind: Kind, value: Option<u64>, label: &'static str) {
    let Some(shared) = SHARED.get() else {
        return;
    };
    let t_ns = now(shared);
    with_buf(|buf| {
        if let Some(value) = value {
            buf.push(t_ns, Phase::Begin, kind, value);
        } else {
            let id = buf.label_id(label);
            buf.push(t_ns, Phase::BeginLabelled, kind, id);
        }
        buf.open = buf.open.saturating_add(1);
    });
}

fn end(kind: Kind) {
    let Some(shared) = SHARED.get() else {
        return;
    };
    let t_ns = now(shared);
    with_buf(|buf| {
        // A buffer handed over in between has no start for this end.
        if buf.open == 0 {
            return;
        }
        buf.push(t_ns, Phase::End, kind, 0);
        buf.close_one();
    });
}

fn hand_over_if_idle() {
    with_buf(|buf| {
        if buf.open == 0 {
            buf.hand_over();
        }
    });
}

fn wait_for_writer() {
    let Some(shared) = SHARED.get() else {
        return;
    };
    let (reply, written) = mpsc::sync_channel(1);
    // A writer that never started takes no message, and then there is nothing to wait for.
    if shared.to_writer.send(ToWriter::Written(reply)).is_ok() {
        let _ = written.recv();
    }
}

fn with_buf(f: impl FnOnce(&mut ThreadBuf)) {
    // A thread that is ending has no buffer any more, and its events went when it did.
    let _ = BUF.try_with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            f(&mut buf);
        }
    });
}

thread_local! {
    static BUF: RefCell<ThreadBuf> = const { RefCell::new(ThreadBuf::new()) };
}

/// A thread's events in pieces of [`CHUNK_EVENTS`], so that adding one never moves the others.
struct Events {
    chunks: Vec<Vec<[u64; 3]>>,
}

impl Events {
    const fn new() -> Self {
        Self { chunks: Vec::new() }
    }

    const fn is_empty(&self) -> bool {
        // A piece is made for an event, so no piece means no event.
        self.chunks.is_empty()
    }

    fn len(&self) -> u64 {
        (self.chunks.iter())
            .map(|chunk| u64::try_from(chunk.len()).unwrap_or(u64::MAX))
            .fold(0, u64::saturating_add)
    }

    fn push(&mut self, event: [u64; 3]) {
        if let Some(last) = self.chunks.last_mut()
            && last.len() < CHUNK_EVENTS
        {
            last.push(event);
            return;
        }
        let mut chunk = Vec::with_capacity(CHUNK_EVENTS);
        chunk.push(event);
        self.chunks.push(chunk);
    }
}

struct ThreadBuf {
    thread: String,
    events: Events,
    labels: Vec<&'static str>,
    last_label: Option<(&'static str, u64)>,
    /// Spans begun and not ended; the buffer is handed over only between spans.
    open: u32,
}

impl ThreadBuf {
    const fn new() -> Self {
        Self {
            thread: String::new(),
            events: Events::new(),
            labels: Vec::new(),
            last_label: None,
            open: 0,
        }
    }

    fn push(&mut self, t_ns: u64, phase: Phase, kind: Kind, value: u64) {
        if self.events.is_empty() {
            if !becomes_holder() {
                return;
            }
            if self.thread.is_empty() {
                // Taken now: the name cannot be asked for any more while the thread ends.
                self.thread = String::from(std::thread::current().name().unwrap_or("unnamed"));
            }
        }
        // The phase goes above the kind; the two share no bit, so adding them joins them.
        let word = phase
            .code()
            .wrapping_shl(32)
            .wrapping_add(u64::from(kind.id()));
        self.events.push([t_ns, word, value]);
    }

    /// Counts one span as ended; after the window, the end of the last one hands the events over.
    fn close_one(&mut self) {
        self.open = self.open.saturating_sub(1);
        if self.open == 0 && !window_is_open() {
            self.hand_over();
        }
    }

    fn label_id(&mut self, label: &'static str) -> u64 {
        if let Some((last, id)) = self.last_label
            && std::ptr::eq(last, label)
        {
            return id;
        }
        let index = self
            .labels
            .iter()
            .position(|known| *known == label)
            .unwrap_or_else(|| {
                self.labels.push(label);
                self.labels.len().saturating_sub(1)
            });
        let id = u64::try_from(index).unwrap_or(u64::MAX);
        self.last_label = Some((label, id));
        id
    }

    /// Sends what the thread holds to the writer. Moving a buffer costs nothing that grows with
    /// it, so the thread goes on at once.
    fn hand_over(&mut self) {
        if self.events.is_empty() {
            return;
        }
        let handed = Handed {
            thread: self.thread.clone(),
            labels: std::mem::take(&mut self.labels),
            events: std::mem::replace(&mut self.events, Events::new()),
        };
        self.last_label = None;
        self.open = 0;
        // The writer takes the buffer off the count once its file is written. Only a buffer that
        // never reaches the writer is taken off here.
        let sent = (SHARED.get())
            .is_some_and(|shared| shared.to_writer.send(ToWriter::Events(handed)).is_ok());
        if !sent {
            note_write_error(&io::Error::other("the frame trace thread is gone"));
            one_buffer_less();
        }
    }
}

impl Drop for ThreadBuf {
    fn drop(&mut self) {
        self.hand_over();
    }
}

fn note_write_error(err: &io::Error) {
    WRITE_ERRORS.fetch_add(1, Ordering::AcqRel);
    let _ = FIRST_WRITE_ERROR.set(err.to_string());
}

/// The trace's own thread: opens and closes the window by the clock, and writes every buffer that
/// a thread hands over, so that no thread of the pipeline waits for the disk. A buffer that comes
/// while the window is open (its thread ended) waits for the close: the disk is not touched, and
/// the clock is not kept waiting, inside the window.
fn keep_window_and_write(from_threads: &Receiver<ToWriter>, start: Duration, length: Duration) {
    let Some(shared) = SHARED.get() else {
        return;
    };
    let closes = start.saturating_add(length);
    let mut files_named = 0_u32;
    // Buffers that came in and have no file yet: more than a moment only inside the window.
    let mut to_write: Vec<Handed> = Vec::new();
    loop {
        // What the clock still owes: the opening, then the closing; after that only threads speak.
        let state = STATE.load(Ordering::Acquire);
        let due = match state {
            BEFORE => Some(start),
            INSIDE => Some(closes),
            _ => None,
        };
        if state != INSIDE {
            write_all(shared, &mut to_write, &mut files_named);
        }
        let message = if let Some(due) = due {
            match from_threads.recv_timeout(due.saturating_sub(shared.epoch.elapsed())) {
                Ok(message) => message,
                Err(RecvTimeoutError::Timeout) => {
                    let opened =
                        STATE.compare_exchange(BEFORE, INSIDE, Ordering::AcqRel, Ordering::Relaxed);
                    if opened.is_err() {
                        close_window();
                    }
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => return,
            }
        } else if let Ok(message) = from_threads.recv() {
            message
        } else {
            return;
        };
        match message {
            ToWriter::Events(handed) => {
                // Files are written in the order their buffers came in.
                to_write.push(handed);
                if STATE.load(Ordering::Acquire) != INSIDE {
                    write_all(shared, &mut to_write, &mut files_named);
                }
            }
            ToWriter::Written(reply) => {
                // Whoever asks closed the window first, so nothing is left waiting for the close.
                write_all(shared, &mut to_write, &mut files_named);
                let _ = reply.send(());
            }
        }
    }
}

fn write_all(shared: &Shared, buffers: &mut Vec<Handed>, files_named: &mut u32) {
    for handed in buffers.drain(..) {
        write_handed(shared, &handed, files_named);
    }
}

/// Writes one thread's buffer to its file and takes it off the count of buffers without a file.
fn write_handed(shared: &Shared, handed: &Handed, files_named: &mut u32) {
    let stem = format!("{}-{files_named}", file_stem(&handed.thread));
    *files_named = files_named.wrapping_add(1);
    // Under another name until it is whole, so that a reader never meets half a file.
    let (part, path) = (
        shared.config.dir.join(format!("{stem}.part")),
        shared.config.dir.join(format!("{stem}.vrft")),
    );
    let written = write_trace(
        &part,
        shared.run,
        &handed.thread,
        &handed.labels,
        &handed.events,
    )
    .and_then(|()| std::fs::rename(&part, &path));
    match written {
        Ok(()) => {
            FILES.fetch_add(1, Ordering::AcqRel);
            EVENTS.fetch_add(handed.events.len(), Ordering::AcqRel);
        }
        Err(err) => {
            let _ = std::fs::remove_file(&part);
            note_write_error(&err);
        }
    }
    one_buffer_less();
}

/// The thread's name with only the characters that every file system takes.
fn file_stem(thread: &str) -> String {
    let stem: String = thread
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if stem.is_empty() {
        String::from("thread")
    } else {
        stem
    }
}

fn write_trace(
    path: &Path,
    run: u64,
    thread: &str,
    labels: &[&'static str],
    events: &Events,
) -> io::Result<()> {
    let mut out = BufWriter::with_capacity(WRITE_BUFFER_BYTES, File::create(path)?);
    out.write_all(&MAGIC)?;
    out.write_all(&VERSION.to_le_bytes())?;
    out.write_all(&run.to_le_bytes())?;
    write_text(&mut out, thread)?;
    write_names_count(&mut out, Kind::ALL.len())?;
    for kind in Kind::ALL {
        out.write_all(&kind.id().to_le_bytes())?;
        write_text(&mut out, kind.name())?;
    }
    write_names_count(&mut out, labels.len())?;
    for label in labels {
        write_text(&mut out, label)?;
    }
    out.write_all(&events.len().to_le_bytes())?;
    for event in events.chunks.iter().flatten() {
        for word in event {
            out.write_all(&word.to_le_bytes())?;
        }
    }
    out.flush()
}

fn write_names_count(out: &mut impl Write, count: usize) -> io::Result<()> {
    match u32::try_from(count) {
        Ok(count) if count <= MAX_NAMES => out.write_all(&count.to_le_bytes()),
        _ => Err(bad("more names than the file format allows")),
    }
}

fn write_text(out: &mut impl Write, text: &str) -> io::Result<()> {
    match u32::try_from(text.len()) {
        Ok(len) if len <= MAX_TEXT_LEN => {
            out.write_all(&len.to_le_bytes())?;
            out.write_all(text.as_bytes())
        }
        _ => Err(bad("text too long for the file format")),
    }
}

/// Reads the file that one thread wrote. A damaged file is an error.
pub fn read(path: &Path) -> io::Result<ThreadTrace> {
    let mut src = BufReader::new(File::open(path)?);
    let mut magic = [0_u8; 8];
    src.read_exact(&mut magic)?;
    if magic != MAGIC {
        return Err(bad("not a frame trace file"));
    }
    if read_u32(&mut src)? != VERSION {
        return Err(bad("unknown frame trace version"));
    }
    let run = read_u64(&mut src)?;
    let thread = read_text(&mut src)?;
    let mut kinds = Vec::new();
    for _ in 0..read_names_count(&mut src)? {
        let mut id = [0_u8; 2];
        src.read_exact(&mut id)?;
        kinds.push((u16::from_le_bytes(id), read_text(&mut src)?));
    }
    let mut labels = Vec::new();
    for _ in 0..read_names_count(&mut src)? {
        labels.push(read_text(&mut src)?);
    }
    let mut events = Vec::new();
    for _ in 0..read_u64(&mut src)? {
        let t_ns = read_u64(&mut src)?;
        let word = read_u64(&mut src)?;
        let value = read_u64(&mut src)?;
        let phase = Phase::from_code(word.wrapping_shr(32)).ok_or_else(|| bad("unknown phase"))?;
        let kind = u16::try_from(word & 0xffff_ffff).map_err(|_| bad("kind out of range"))?;
        events.push(Event {
            t_ns,
            phase,
            kind,
            value,
        });
    }
    if src.read(&mut [0_u8])? != 0 {
        return Err(bad("bytes after the last event"));
    }
    Ok(ThreadTrace {
        run,
        thread,
        kinds,
        labels,
        events,
    })
}

fn bad(what: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}

fn read_u32(src: &mut impl Read) -> io::Result<u32> {
    let mut raw = [0_u8; 4];
    src.read_exact(&mut raw)?;
    Ok(u32::from_le_bytes(raw))
}

fn read_u64(src: &mut impl Read) -> io::Result<u64> {
    let mut raw = [0_u8; 8];
    src.read_exact(&mut raw)?;
    Ok(u64::from_le_bytes(raw))
}

fn read_names_count(src: &mut impl Read) -> io::Result<u32> {
    let count = read_u32(src)?;
    if count > MAX_NAMES {
        return Err(bad("more names than the file format allows"));
    }
    Ok(count)
}

fn read_text(src: &mut impl Read) -> io::Result<String> {
    let len = read_u32(src)?;
    if len > MAX_TEXT_LEN {
        return Err(bad("text longer than the file format allows"));
    }
    let mut raw = vec![0_u8; usize::try_from(len).map_err(|_| bad("text length"))?];
    src.read_exact(&mut raw)?;
    String::from_utf8(raw).map_err(|_| bad("text is not UTF-8"))
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::path::PathBuf;

    use super::{
        ArmError, CHUNK_EVENTS, Event, Events, Kind, MAX_NAMES, MAX_TEXT_LEN, NOT_A_CALL, Phase,
        SLOW_NS_MAX, SLOW_TAG_MAX, ThreadBuf, file_stem, halt_value, lasted_over, read, slow_value,
        split_slow_value, write_text, write_trace,
    };

    /// Run number of the files that these tests write.
    const RUN: u64 = 1_766_800_000_000;

    fn scratch_file(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("viberden-frame-trace-unit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    fn events_of(events: &[[u64; 3]]) -> Events {
        let mut all = Events::new();
        for event in events {
            all.push(*event);
        }
        all
    }

    #[test]
    fn kinds_have_distinct_numbers_and_distinct_names() {
        let ids: HashSet<u16> = Kind::ALL.iter().map(|kind| kind.id()).collect();
        let names: HashSet<&str> = Kind::ALL.iter().map(|kind| kind.name()).collect();
        assert_eq!(ids.len(), Kind::ALL.len());
        assert_eq!(names.len(), Kind::ALL.len());
        assert!(!ids.contains(&0));
        assert_eq!(Kind::Op.id(), 2);
        assert_eq!(Kind::Op.name(), "op");
        assert_eq!(Kind::GateHold.name(), "gate_hold");
    }

    #[test]
    fn phase_codes_read_back_and_unknown_codes_do_not() {
        for phase in [Phase::Point, Phase::Begin, Phase::End, Phase::BeginLabelled] {
            assert_eq!(Phase::from_code(phase.code()), Some(phase));
        }
        assert_eq!(Phase::Point.code(), 0);
        assert_eq!(Phase::BeginLabelled.code(), 3);
        assert_eq!(Phase::from_code(4), None);
    }

    #[test]
    fn slow_value_keeps_the_tag_and_caps_both_parts() {
        assert_eq!(split_slow_value(slow_value(7, 5)), (7, 5));
        assert_eq!(slow_value(1, 0), 1 << 40);
        assert_eq!(split_slow_value(slow_value(4396, 524_300)), (4396, 524_300));
        assert_eq!(
            split_slow_value(slow_value(u32::MAX, u64::MAX)),
            (SLOW_TAG_MAX, SLOW_NS_MAX)
        );
        assert_eq!(split_slow_value(u64::MAX), (SLOW_TAG_MAX, SLOW_NS_MAX));
    }

    #[test]
    fn every_arming_error_says_what_went_wrong() {
        assert!(ArmError::AlreadyArmed.to_string().contains("armed already"));
        let dir = ArmError::Dir(std::io::Error::other("no such disk")).to_string();
        assert!(
            dir.contains("directory") && dir.contains("no such disk"),
            "{dir}"
        );
        let thread = ArmError::Thread(std::io::Error::other("no threads left")).to_string();
        assert!(
            thread.contains("frame trace thread") && thread.contains("no threads left"),
            "{thread}"
        );
    }

    #[test]
    fn halt_value_puts_the_thread_above_the_reason() {
        assert_eq!(halt_value(86, 0x0b), (86 << 32) | 0x0b);
        assert_eq!(halt_value(1, NOT_A_CALL), (1 << 32) | 0x1000);
        assert_eq!(halt_value(0, 0), 0);
    }

    #[test]
    fn a_time_counts_as_slow_only_above_the_limit() {
        assert!(lasted_over(6, 5));
        assert!(!lasted_over(5, 5));
        assert!(!lasted_over(4, 5));
    }

    #[test]
    fn file_stem_keeps_only_characters_safe_in_a_file_name() {
        assert_eq!(file_stem("viberden-gpu_back"), "viberden-gpu_back");
        assert_eq!(file_stem("a b/c:d"), "a_b_c_d");
        assert_eq!(file_stem(""), "thread");
    }

    #[test]
    fn label_ids_follow_first_use_and_compare_by_text() {
        let mut buf = ThreadBuf::new();
        let other_draw: &'static str = Box::leak(String::from("draw").into_boxed_str());
        assert_eq!(buf.label_id("draw"), 0);
        assert_eq!(buf.label_id("draw"), 0);
        assert_eq!(buf.label_id("clear"), 1);
        assert_eq!(buf.label_id(other_draw), 0);
        assert_eq!(buf.label_id("clear"), 1);
        assert_eq!(buf.label_id("compute"), 2);
        assert_eq!(buf.labels, ["draw", "clear", "compute"]);
    }

    #[test]
    fn events_fill_one_piece_before_they_start_the_next() {
        let mut events = Events::new();
        assert!(events.is_empty());
        assert_eq!(events.len(), 0);
        events.push([1, 2, 3]);
        assert!(!events.is_empty());
        let first_piece = events.chunks[0].as_ptr();
        for n in 1..CHUNK_EVENTS {
            events.push([u64::try_from(n).unwrap(), 0, 0]);
        }
        // The piece is full and still the one it was: nothing was moved to make room.
        assert_eq!(events.chunks.len(), 1);
        assert_eq!(events.chunks[0].len(), CHUNK_EVENTS);
        assert_eq!(events.chunks[0].as_ptr(), first_piece);
        events.push([7, 8, 9]);
        assert_eq!(events.chunks.len(), 2);
        assert_eq!(events.chunks[0].len(), CHUNK_EVENTS);
        assert_eq!(events.chunks[0].as_ptr(), first_piece);
        assert_eq!(events.chunks[1], [[7, 8, 9]]);
        assert_eq!(events.len(), u64::try_from(CHUNK_EVENTS).unwrap() + 1);
    }

    #[test]
    fn a_written_trace_reads_back_the_same() {
        let path = scratch_file("round-trip.vrft");
        let events = [
            [10, (3 << 32) | u64::from(Kind::Op.id()), 1],
            [25, (2 << 32) | u64::from(Kind::Op.id()), 0],
            [30, u64::from(Kind::Present.id()), u64::MAX],
        ];
        // A text of exactly the longest length still goes through.
        let longest: &'static str = Box::leak(
            "a".repeat(usize::try_from(MAX_TEXT_LEN).unwrap())
                .into_boxed_str(),
        );
        write_trace(
            &path,
            RUN,
            "viberden-gpu-back",
            &["draw", "clear", longest],
            &events_of(&events),
        )
        .unwrap();
        let trace = read(&path).unwrap();
        assert_eq!(trace.run, RUN);
        assert_eq!(trace.thread, "viberden-gpu-back");
        assert_eq!(trace.labels, ["draw", "clear", longest]);
        let kinds: Vec<(u16, String)> = Kind::ALL
            .iter()
            .map(|kind| (kind.id(), String::from(kind.name())))
            .collect();
        assert_eq!(trace.kinds, kinds);
        assert_eq!(
            trace.events,
            [
                Event {
                    t_ns: 10,
                    phase: Phase::BeginLabelled,
                    kind: Kind::Op.id(),
                    value: 1
                },
                Event {
                    t_ns: 25,
                    phase: Phase::End,
                    kind: Kind::Op.id(),
                    value: 0
                },
                Event {
                    t_ns: 30,
                    phase: Phase::Point,
                    kind: Kind::Present.id(),
                    value: u64::MAX
                },
            ]
        );
    }

    #[test]
    fn events_of_more_than_one_piece_are_all_written_in_order() {
        let path = scratch_file("two-pieces.vrft");
        let mut events = Events::new();
        let count = u64::try_from(CHUNK_EVENTS).unwrap() + 2;
        for n in 0..count {
            events.push([n, u64::from(Kind::Present.id()), n * 3]);
        }
        write_trace(&path, RUN, "t", &[], &events).unwrap();
        let trace = read(&path).unwrap();
        assert_eq!(u64::try_from(trace.events.len()).unwrap(), count);
        assert!(
            (trace.events.iter().zip(0_u64..))
                .all(|(event, n)| event.t_ns == n && event.value == n * 3)
        );
    }

    /// `tools/frame-trace/frame_trace.py` reads the same file in its own test, so the two readers
    /// and the writer agree on the format.
    #[test]
    fn the_reader_tools_sample_file_is_what_the_writer_writes() {
        let labelled = Phase::BeginLabelled.code() << 32;
        let begin = Phase::Begin.code() << 32;
        let end = Phase::End.code() << 32;
        let op = u64::from(Kind::Op.id());
        let idle = u64::from(Kind::Idle.id());
        let present = u64::from(Kind::Present.id());
        let events = [
            [1000, labelled + op, 0],
            [3000, end + op, 0],
            [3000, begin + idle, 0],
            [4000, end + idle, 0],
            [5000, present, 0],
            [6000, labelled + op, 1],
            [
                6500,
                u64::from(Kind::GateHold.id()),
                slow_value(4396, 524_300),
            ],
            [9000, end + op, 0],
            [
                9500,
                u64::from(Kind::GuestHalt.id()),
                halt_value(3, NOT_A_CALL),
            ],
            [10000, present, 0],
        ];
        let path = scratch_file("fixture.vrft");
        write_trace(
            &path,
            RUN,
            "viberden-gpu-back",
            &["DrawBase", "ClearSurface"],
            &events_of(&events),
        )
        .unwrap();
        let written = std::fs::read(&path).unwrap();
        let sample: &[u8] = include_bytes!("../../../tools/frame-trace/fixture.vrft");
        assert!(
            written == sample,
            "the file format or the list of kinds changed: copy {} over \
             tools/frame-trace/fixture.vrft and run python -I tools/frame-trace/test_frame_trace.py",
            path.display()
        );
    }

    #[test]
    fn a_damaged_file_is_an_error() {
        let path = scratch_file("damaged.vrft");
        let events = [[10, u64::from(Kind::Present.id()), 0]];
        write_trace(&path, RUN, "t", &["draw"], &events_of(&events)).unwrap();
        let good = std::fs::read(&path).unwrap();
        assert!(read(&path).is_ok());

        // Cut anywhere, the file ends before what its counts promise.
        for len in [0, 7, 11, 13, 21, good.len() / 2, good.len() - 1] {
            std::fs::write(&path, &good[..len]).unwrap();
            assert!(read(&path).is_err(), "cut at {len}");
        }
        let mut wrong_magic = good.clone();
        wrong_magic[0] = b'X';
        std::fs::write(&path, &wrong_magic).unwrap();
        assert!(read(&path).is_err());
        let mut wrong_version = good.clone();
        wrong_version[8] = 2;
        std::fs::write(&path, &wrong_version).unwrap();
        assert!(read(&path).is_err());
        // The last event's middle word holds the phase in its high half.
        let mut wrong_phase = good.clone();
        let at = good.len() - 9;
        wrong_phase[at] = 9;
        std::fs::write(&path, &wrong_phase).unwrap();
        assert!(read(&path).is_err());
        let mut wrong_kind = good.clone();
        wrong_kind[good.len() - 14] = 1;
        std::fs::write(&path, &wrong_kind).unwrap();
        assert!(read(&path).is_err());
        // A text length beyond the format's limit, where the thread name starts.
        let mut long_text = good.clone();
        long_text[20..24].copy_from_slice(&(MAX_TEXT_LEN + 1).to_le_bytes());
        std::fs::write(&path, &long_text).unwrap();
        assert!(read(&path).is_err());
        // Anything after the events that the count promises is not this format's.
        let mut one_more = good.clone();
        one_more.push(0);
        std::fs::write(&path, &one_more).unwrap();
        let refused = read(&path).unwrap_err().to_string();
        assert!(refused.contains("after the last event"), "{refused}");
        // More kinds than a file may name: refused before any of them is read.
        let mut many_kinds = good;
        many_kinds[25..29].copy_from_slice(&(MAX_NAMES + 1).to_le_bytes());
        std::fs::write(&path, &many_kinds).unwrap();
        let refused = read(&path).unwrap_err().to_string();
        assert!(refused.contains("more names"), "{refused}");
    }

    #[test]
    fn a_file_names_as_many_labels_as_the_format_allows_and_no_more() {
        let path = scratch_file("labels.vrft");
        let most = usize::try_from(MAX_NAMES).unwrap();
        let mut labels: Vec<&'static str> = vec!["x"; most];
        write_trace(&path, RUN, "t", &labels, &Events::new()).unwrap();
        assert_eq!(read(&path).unwrap().labels.len(), most);
        labels.push("x");
        assert!(write_trace(&path, RUN, "t", &labels, &Events::new()).is_err());
    }

    #[test]
    fn text_up_to_the_limit_is_written_and_longer_text_is_refused() {
        let at_limit = "a".repeat(usize::try_from(MAX_TEXT_LEN).unwrap());
        let mut out = Vec::new();
        write_text(&mut out, &at_limit).unwrap();
        assert_eq!(out.len(), at_limit.len() + 4);
        let over = "a".repeat(at_limit.len() + 1);
        assert!(write_text(&mut Vec::new(), &over).is_err());
    }
}
