//! One native video decoder session (`INativeVideoCodec`): codec, registered images, the fence
//! sequence of its operation syncpoint, queued input, decoded pictures and output properties.
//!
//! Pure state machine; the service layer owns the IPC, the syncpoint table and guest memory and
//! applies what each call returns. On the reference path decoding is synchronous: a picture is
//! decoded when an image waits for one, so outputs depend only on the guest's calls. After
//! [`VideoSession::work_ahead`] the calls only queue, and threads of the service take the work out
//! in two halves ([`VideoSession::begin_decode`], [`VideoSession::begin_fill`]) that they run
//! without the session, as the decoder of the console runs beside the guest.
//!
//! Fence rules (each fixes a Vibeden bug, see `docs/architecture.md` §8.4.1):
//! - every image handed to the decoder gets the next completion value; each written frame
//!   advances the syncpoint by one, filling images in completion order;
//! - releasing an image the decoder already holds returns the fence it has (no new value);
//! - a release while stopped, or after the stream ended with nothing queued, completes at once
//!   (its fence is the syncpoint's current value);
//! - Stop and Finalize reach every fence handed out;
//! - an image whose client release fence has not passed is never written: the session waits.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use viberden_state::{SaveState, StateError, StateReader, StateWriter};

use crate::backend::{BackendError, Picture, StreamDecoder, VideoBackend};
use crate::codec::{Codec, CodecSelection, avcc_to_annex_b, select_codec, to_annex_b};
use crate::convert::{ConvertError, ConvertScratch, write_picture};
use crate::feed::DecoderFeed;
use crate::input_queue::{InputQueue, PendingInput};
use crate::layout::ImageLayout;

/// Most images one decoder registers.
pub const MAX_IMAGES: usize = 32;
/// Submission ids remembered for their timestamps (pictures some codecs never output, such as
/// hidden VP9 frames, would otherwise grow the map forever).
const MAX_TIMESTAMPS: usize = 64;
/// Pictures decoded ahead of the images the guest gives back (as Vibeden).
const MAX_DECODED_AHEAD: usize = 4;

/// Why a call failed; the service maps each to its HOS result code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, SaveState)]
pub enum VideoError {
    /// Called in the wrong state.
    InvalidState,
    /// Unknown image id.
    NotFound,
    /// Too many images, or no syncpoint left.
    OutOfResource,
    /// Sizes do not fit (image smaller than the stream, input over capacity, memory mismatch).
    InvalidSize,
    /// Codec or picture format not supported.
    NotImplemented,
    /// The decoder rejected the bitstream.
    InvalidArgument,
    /// Input queue full: the client waits for the submission event (`0x1c266f`).
    Busy,
    /// No output frame ready (`0x1c286f`).
    NoOutput,
}

/// `Configure` parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, SaveState)]
pub struct VideoConfig {
    /// Stream width.
    pub width: u32,
    /// Stream height.
    pub height: u32,
    /// Frames per second.
    pub frame_rate: u32,
    /// Largest packet.
    pub input_capacity: u32,
}

/// `InitializeByTransferMemory` parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, SaveState)]
pub struct VideoInit {
    /// Work memory size.
    pub memory_size: u64,
    /// Numeric codec tag (not unique across SDK versions; `Configure` names the codec).
    pub codec: u32,
}

/// Where an image's bytes live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, SaveState)]
pub struct ImageTarget {
    /// Pool layout.
    pub layout: ImageLayout,
    /// Guest virtual address of this image.
    pub address: u64,
}

/// A fence: syncpoint id and value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, SaveState)]
pub struct Fence {
    /// Syncpoint id.
    pub syncpoint: u32,
    /// Value it must reach.
    pub value: u32,
}

/// Bytes to write into guest memory for one decoded frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameWrite {
    /// Guest virtual address.
    pub address: u64,
    /// Image bytes.
    pub bytes: Vec<u8>,
}

/// What a pumping call produced for the service to apply.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Effects {
    /// Frames to write into guest images.
    pub writes: Vec<FrameWrite>,
    /// Increments to apply to the operation syncpoint (after the writes).
    pub syncpoint_increments: u32,
}

/// Diagnostic counters (logged in the session summary).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VideoCounters {
    /// Packets accepted.
    pub inputs: u64,
    /// Packets refused busy.
    pub busy: u64,
    /// Frames written to images.
    pub frames: u64,
    /// Releases of an image the decoder already held.
    pub idle_releases: u64,
    /// Releases completed at once (stopped, or after the end of the stream).
    pub immediate_releases: u64,
    /// Pumps that stopped at an image whose release fence had not passed.
    pub release_fence_waits: u64,
    /// Packets the decoder rejected.
    pub decode_errors: u64,
    /// Fences reached by Stop or Finalize without a frame.
    pub fences_completed_on_stop: u64,
}

#[derive(Debug, SaveState)]
struct Image {
    id: u32,
    target: ImageTarget,
    /// Held by the decoder, waiting for a frame (`false`: the client owns it).
    with_decoder: bool,
    completion: u32,
    release_fence: Option<Fence>,
}

#[derive(Debug, SaveState)]
struct Decoded {
    picture: Option<Picture>,
    timestamp: u64,
    eos: bool,
}

/// The decoder with what it needs to name its pictures. One thread has it at a time.
#[derive(Debug)]
struct Stream {
    decoder: Box<dyn StreamDecoder>,
    codec: Codec,
    /// What the decoder was opened with.
    extradata: Vec<u8>,
    timestamps: BTreeMap<u64, u64>,
    feed: DecoderFeed,
    /// After a save state was loaded: pictures that came out of this decoder before they had come
    /// out of the one that was saved, and the other way round.
    early: Vec<Picture>,
    delivered: BTreeSet<u64>,
}

/// In place of the decoder goes what it was fed.
impl SaveState for Stream {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.feed.packets().map(drop)?;
        self.codec.save(w)?;
        self.extradata.save(w)?;
        self.timestamps.save(w)?;
        self.feed.save(w)
    }

    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        let (codec, extradata) = (Codec::load(r)?, Vec::load(r)?);
        let timestamps = BTreeMap::<u64, u64>::load(r)?;
        let feed = DecoderFeed::load(r)?;
        let backend = r.host::<Arc<dyn VideoBackend>>()?;
        let mut decoder = (backend.open(codec, &extradata))
            .map_err(|err| StateError::Unsupported(format!("the video ({err})")))?;
        let (mut early, mut delivered) = (Vec::new(), BTreeSet::new());
        for packet in feed.packets()? {
            // What the decoder did not like then, it does not like now, and the session knows.
            let _ = decoder.decode(&packet.bytes, packet.submission_id, &mut early);
            if !timestamps.contains_key(&packet.submission_id) {
                delivered.insert(packet.submission_id);
            }
        }
        early.retain(|picture| !delivered.remove(&picture.submission_id));
        Ok(Self {
            decoder,
            codec,
            extradata,
            timestamps,
            feed,
            early,
            delivered,
        })
    }
}

impl Stream {
    fn new(decoder: Box<dyn StreamDecoder>, codec: Codec, extradata: &[u8]) -> Self {
        Self {
            decoder,
            codec,
            extradata: extradata.to_vec(),
            timestamps: BTreeMap::new(),
            feed: DecoderFeed::default(),
            early: Vec::new(),
            delivered: BTreeSet::new(),
        }
    }

    fn flush(&mut self) {
        self.timestamps.clear();
        self.decoder.flush();
        self.starts_clean();
    }

    fn starts_clean(&mut self) {
        self.feed.clear();
        self.early.clear();
        self.delivered.clear();
    }

    fn decode(&mut self, input: &PendingInput) -> Result<Vec<Decoded>, VideoError> {
        let mut pictures = std::mem::take(&mut self.early);
        let result = if input.eos {
            let drained = self.decoder.drain(&mut pictures);
            pictures.retain(|picture| !self.delivered.remove(&picture.submission_id));
            self.starts_clean();
            drained
        } else {
            while self.timestamps.len() >= MAX_TIMESTAMPS {
                self.timestamps.pop_first();
            }
            self.timestamps.insert(input.submission_id, input.timestamp);
            let packet = if self.codec == Codec::H264 {
                to_annex_b(&input.bytes)
            } else {
                input.bytes.clone()
            };
            let decoded = self
                .decoder
                .decode(&packet, input.submission_id, &mut pictures);
            self.feed.push(self.codec, packet, input.submission_id);
            pictures.retain(|picture| !self.delivered.remove(&picture.submission_id));
            decoded
        };
        result.map_err(|error| match error {
            BackendError::Unsupported(_) => VideoError::NotImplemented,
            BackendError::InvalidData(_) | BackendError::Unavailable(_) => {
                VideoError::InvalidArgument
            }
        })?;
        let mut decoded: Vec<Decoded> = pictures
            .into_iter()
            .map(|picture| Decoded {
                timestamp: self
                    .timestamps
                    .remove(&picture.submission_id)
                    .unwrap_or(input.timestamp),
                picture: Some(picture),
                eos: false,
            })
            .collect();
        if input.eos {
            // The last picture carries the end of stream; an empty record only when none is left.
            match decoded.last_mut() {
                Some(last) => last.eos = true,
                None => decoded.push(Decoded {
                    picture: None,
                    timestamp: input.timestamp,
                    eos: true,
                }),
            }
        }
        Ok(decoded)
    }
}

/// A packet on its way through the decoder, which it takes along.
#[derive(Debug)]
pub struct DecodeJob {
    stream: Stream,
    input: PendingInput,
    result: Result<Vec<Decoded>, VideoError>,
}

impl DecodeJob {
    /// Decodes; hand the job back with [`VideoSession::finish_decode`].
    pub fn run(&mut self) {
        self.result = self.stream.decode(&self.input);
    }
}

/// A decoded picture and the image it goes to.
#[derive(Debug)]
pub struct FillJob {
    pos: usize,
    id: u32,
    target: ImageTarget,
    frame: Decoded,
}

impl FillJob {
    /// Id of the image.
    #[must_use]
    pub const fn image(&self) -> u32 {
        self.id
    }

    /// The bytes for the image, `None` for an end of stream without a picture.
    pub fn render(&self, scratch: &mut ConvertScratch) -> Result<Option<FrameWrite>, VideoError> {
        let Some(picture) = &self.frame.picture else {
            return Ok(None);
        };
        let bytes = write_picture(picture, &self.target.layout, scratch).map_err(|e| match e {
            ConvertError::TooLarge | ConvertError::Inconsistent | ConvertError::Swizzle => {
                VideoError::NotImplemented
            }
        })?;
        Ok(Some(FrameWrite {
            address: self.target.address,
            bytes,
        }))
    }
}

/// What [`VideoSession::begin_fill`] found.
#[derive(Debug)]
pub enum FillStep {
    /// No image or no picture.
    Idle,
    /// The next image waits for the guest's GPU to stop reading it.
    Blocked(Fence),
    /// Work for the caller.
    Job(FillJob),
}

/// One decoder session. It is saved while it is held and no job is out.
#[derive(Debug, Default, SaveState)]
pub struct VideoSession {
    init: Option<VideoInit>,
    /// Absent while a [`DecodeJob`] has it.
    stream: Option<Stream>,
    codec: Option<Codec>,
    config: Option<VideoConfig>,
    images: Vec<Image>,
    syncpoint: Option<u32>,
    /// Mirror of the operation syncpoint (only this session increments it).
    syncpoint_value: u32,
    next_completion: u32,
    inputs: InputQueue,
    decoded: VecDeque<Decoded>,
    outputs: VecDeque<[u32; 16]>,
    started: bool,
    stream_ended: bool,
    /// Images given back after the last packet of a stream and before its last picture.
    released_in_tail: bool,
    /// The last packet accepted ends the stream.
    end_queued: bool,
    /// Decoding runs beside the guest's calls.
    ahead: bool,
    /// Work handed out and not back.
    decoding: bool,
    filling: bool,
    /// No new work is handed out: a call waits for what is out.
    held: bool,
    /// What went wrong beside the guest's calls; the next one reports it.
    failure: Option<VideoError>,
    #[state(skip, reason = "room for work")]
    scratch: ConvertScratch,
    #[state(skip, reason = "only a report")]
    counters: VideoCounters,
}

/// `a` is at or past `b` in wrapping syncpoint order.
const fn reached(current: u32, value: u32) -> bool {
    current.wrapping_sub(value) < 0x8000_0000
}

impl VideoSession {
    /// A fresh, uninitialized session.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Codec opened by `Configure`.
    #[must_use]
    pub const fn codec(&self) -> Option<Codec> {
        self.codec
    }

    /// Diagnostic counters.
    #[must_use]
    pub const fn counters(&self) -> VideoCounters {
        self.counters
    }

    /// The operation syncpoint, once an image is registered.
    #[must_use]
    pub const fn syncpoint(&self) -> Option<u32> {
        self.syncpoint
    }

    /// Whether `Configure` succeeded.
    #[must_use]
    pub const fn configured(&self) -> bool {
        self.config.is_some()
    }

    /// `InitializeByTransferMemory` (cmds `200`/`201`): keeps the work memory; `Configure` picks
    /// the codec by name.
    pub fn initialize(
        &mut self,
        init: VideoInit,
        transfer_memory_size: u64,
    ) -> Result<(), VideoError> {
        if self.init.is_some() {
            return Err(VideoError::InvalidState);
        }
        if init.memory_size == 0 || init.memory_size != transfer_memory_size {
            return Err(VideoError::InvalidSize);
        }
        self.init = Some(init);
        Ok(())
    }

    /// `Configure` (cmd `101`): opens the decoder named by `name` (a MIME name, H.264
    /// codec-specific data, or empty for an H.264 initialization).
    pub fn configure(
        &mut self,
        config: VideoConfig,
        name: &[u8],
        backend: &dyn VideoBackend,
    ) -> Result<Codec, ConfigureFailure> {
        let Some(init) = self.init else {
            return Err(ConfigureFailure::new(
                VideoError::InvalidState,
                "not initialized",
            ));
        };
        if self.config.is_some() {
            return Err(ConfigureFailure::new(
                VideoError::InvalidState,
                "already configured",
            ));
        }
        let (codec, extradata) = match select_codec(name) {
            CodecSelection::Named(codec) => (codec, &[][..]),
            CodecSelection::H264Extradata(data) => (Codec::H264, data),
            CodecSelection::Empty if init.codec == 0 => (Codec::H264, &[][..]),
            CodecSelection::Empty | CodecSelection::Unknown => {
                return Err(ConfigureFailure::new(
                    VideoError::NotImplemented,
                    "codec name not recognized",
                ));
            }
        };
        if u64::from(config.input_capacity) > init.memory_size {
            return Err(ConfigureFailure::new(
                VideoError::InvalidSize,
                "input capacity exceeds the work memory",
            ));
        }
        // Decoders take parameter sets as Annex B; an `avcC` record is rewritten to it.
        let annex_b = avcc_to_annex_b(extradata);
        let extradata = annex_b.as_deref().unwrap_or(extradata);
        let (decoder, extradata) = match backend.open(codec, extradata) {
            Ok(decoder) => (decoder, extradata),
            Err(first) if !extradata.is_empty() => {
                let decoder = (backend.open(codec, &[]))
                    .map_err(|e| ConfigureFailure::backend(&first, &e))?;
                (decoder, &[][..])
            }
            Err(error) => return Err(ConfigureFailure::backend(&error, &error)),
        };
        self.stream = Some(Stream::new(decoder, codec, extradata));
        self.codec = Some(codec);
        self.config = Some(config);
        Ok(codec)
    }

    /// `RegisterImage` (cmd `311`): gives the decoder an image. `allocate_syncpoint` returns a
    /// fresh syncpoint and its current value, called once per session.
    pub fn register_image(
        &mut self,
        id: u32,
        target: ImageTarget,
        allocate_syncpoint: &mut dyn FnMut() -> Option<(u32, u32)>,
    ) -> Result<Fence, VideoError> {
        let config = self.config.ok_or(VideoError::InvalidState)?;
        if self.started {
            return Err(VideoError::InvalidState);
        }
        if self.images.len() >= MAX_IMAGES {
            return Err(VideoError::OutOfResource);
        }
        if self.images.iter().any(|i| i.id == id) {
            return Err(VideoError::InvalidState);
        }
        if target.layout.width < config.width || target.layout.height < config.height {
            return Err(VideoError::InvalidSize);
        }
        let syncpoint = if let Some(id) = self.syncpoint {
            id
        } else {
            let (id, value) = allocate_syncpoint().ok_or(VideoError::OutOfResource)?;
            self.syncpoint = Some(id);
            self.syncpoint_value = value;
            self.next_completion = value;
            id
        };
        let completion = self.take_completion();
        self.images.push(Image {
            id,
            target,
            with_decoder: true,
            completion,
            release_fence: None,
        });
        Ok(Fence {
            syncpoint,
            value: completion,
        })
    }

    fn take_completion(&mut self) -> u32 {
        self.next_completion = self.next_completion.wrapping_add(1);
        self.next_completion
    }

    /// `UnregisterImage` (cmd `212`).
    pub fn unregister_image(&mut self, id: u32) -> Result<(), VideoError> {
        if self.started {
            return Err(VideoError::InvalidState);
        }
        let pos = self
            .images
            .iter()
            .position(|i| i.id == id)
            .ok_or(VideoError::NotFound)?;
        self.images.remove(pos);
        Ok(())
    }

    /// `Start` (cmd `6`): also resumes after Flush, and succeeds when already running.
    pub fn start(&mut self) -> Result<(), VideoError> {
        // `config` and `stream` are set together by `configure`.
        if self.config.is_none() || self.images.is_empty() {
            return Err(VideoError::InvalidState);
        }
        self.started = true;
        Ok(())
    }

    /// `Submit` (cmd `109`): queues a packet (`eos` with no bytes ends the stream) and pumps.
    /// Returns the bytes consumed.
    pub fn submit(
        &mut self,
        bytes: &[u8],
        timestamp: u64,
        eos: bool,
        transfer_memory_size: u64,
        release_fence_reached: &dyn Fn(Fence) -> bool,
        effects: &mut Effects,
    ) -> Result<u64, VideoError> {
        let config = self.config.ok_or(VideoError::InvalidState)?;
        if !self.started {
            return Err(VideoError::InvalidState);
        }
        let len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        if len > u64::from(config.input_capacity) || bytes.is_empty() != eos {
            return Err(VideoError::InvalidSize);
        }
        let outcome = self
            .inputs
            .submit(bytes.to_vec(), timestamp, eos, transfer_memory_size);
        if outcome.accepted.is_none() {
            self.counters.busy = self.counters.busy.saturating_add(1);
            return Err(VideoError::Busy);
        }
        self.counters.inputs = self.counters.inputs.saturating_add(1);
        self.stream_ended = false;
        self.end_queued = eos;
        self.released_in_tail = false;
        self.pump(release_fence_reached, effects)?;
        Ok(len)
    }

    /// Whether a packet would be accepted now (the submission event's state).
    #[must_use]
    pub fn has_input_room(&self, transfer_memory_size: u64) -> bool {
        self.inputs.has_room(transfer_memory_size)
    }

    /// [`Self::has_input_room`] for the transfer memory the session was initialized with.
    #[must_use]
    pub fn has_input_room_now(&self) -> bool {
        self.init
            .is_some_and(|init| self.inputs.has_room(init.memory_size))
    }

    /// `ReleaseImage` (cmd `314`): the client gives an image back, readable by the decoder once
    /// `release_fence` (if any) has passed. Returns the image's completion fence.
    pub fn release_image(
        &mut self,
        id: u32,
        release_fence: Option<Fence>,
        release_fence_reached: &dyn Fn(Fence) -> bool,
        effects: &mut Effects,
    ) -> Result<Fence, VideoError> {
        if self.config.is_none() {
            return Err(VideoError::InvalidState);
        }
        let syncpoint = self.syncpoint.ok_or(VideoError::InvalidState)?;
        let pos = self
            .images
            .iter()
            .position(|i| i.id == id)
            .ok_or(VideoError::NotFound)?;
        if !self.started || (self.stream_ended && self.idle_stream()) {
            // Nothing will fill an image again: the release completes now. Every other image the
            // decoder waits to fill is complete too, and the sequence restarts at the current
            // value (Vibeden `EDEN_NX2_VDEC_EOS_RELEASE_NOW`, Eglantine's behavior).
            // Complete every outstanding acquisition, including unused pool slots.
            let outstanding = self.complete_images_held()?;
            effects.syncpoint_increments = effects.syncpoint_increments.saturating_add(outstanding);
            let now = self.syncpoint_value;
            if let Some(image) = self.images.get_mut(pos) {
                image.with_decoder = true;
                image.completion = now;
                // The decoder's completion does not release the client's GPU reads.
                if release_fence.is_some() {
                    image.release_fence = release_fence;
                }
            }
            self.counters.immediate_releases = self.counters.immediate_releases.saturating_add(1);
            return Ok(Fence {
                syncpoint,
                value: now,
            });
        }
        self.released_in_tail |= self.end_queued;
        let already_held = self.images.get(pos).is_some_and(|i| i.with_decoder);
        let completion = if already_held {
            self.counters.idle_releases = self.counters.idle_releases.saturating_add(1);
            self.images
                .get(pos)
                .map_or(self.next_completion, |i| i.completion)
        } else {
            let completion = self.take_completion();
            if let Some(image) = self.images.get_mut(pos) {
                image.with_decoder = true;
                image.completion = completion;
                image.release_fence = release_fence;
            }
            completion
        };
        self.pump(release_fence_reached, effects)?;
        Ok(Fence {
            syncpoint,
            value: completion,
        })
    }

    /// Nothing is queued, decoded or on its way.
    fn idle_stream(&self) -> bool {
        self.inputs.is_empty() && self.decoded.is_empty() && !self.decoding && !self.filling
    }

    /// Reaches the fence of every image the decoder has, which no picture will fill, and returns
    /// the increments.
    fn complete_images_held(&mut self) -> Result<u32, VideoError> {
        let outstanding = self.next_completion.wrapping_sub(self.syncpoint_value);
        if outstanding >= 0x8000_0000 {
            return Err(VideoError::InvalidState);
        }
        self.syncpoint_value = self.next_completion;
        for image in self.images.iter_mut().filter(|i| i.with_decoder) {
            image.completion = self.syncpoint_value;
        }
        Ok(outstanding)
    }

    /// `GetOutputProperties` (cmd `213`): pumps, then returns the oldest output record
    /// (`[image, width, height, picture width, picture height, 0, timestamp ns lo, hi, eos, ...]`).
    pub fn take_output(
        &mut self,
        release_fence_reached: &dyn Fn(Fence) -> bool,
        effects: &mut Effects,
    ) -> Result<[u32; 16], VideoError> {
        self.pump(release_fence_reached, effects)?;
        self.outputs.pop_front().ok_or(VideoError::NoOutput)
    }

    /// `Flush` (cmd `8`): drops queued input and decoded pictures; outputs the client has not
    /// fetched give their images back to the decoder.
    pub fn flush(&mut self) -> Result<(), VideoError> {
        // Running implies configured.
        if !self.started {
            return Err(VideoError::InvalidState);
        }
        for record in std::mem::take(&mut self.outputs) {
            let id = record[0];
            if let Some(pos) = self
                .images
                .iter()
                .position(|i| i.id == id && !i.with_decoder)
            {
                let completion = self.take_completion();
                if let Some(image) = self.images.get_mut(pos) {
                    image.with_decoder = true;
                    image.completion = completion;
                    image.release_fence = None;
                }
            }
        }
        self.drop_stream();
        Ok(())
    }

    fn drop_stream(&mut self) {
        self.inputs.clear();
        self.decoded.clear();
        self.end_queued = false;
        self.released_in_tail = false;
        self.failure = None;
        if let Some(stream) = self.stream.as_mut() {
            stream.flush();
        }
    }

    /// From now on calls only queue packets and images, and whoever called this runs the jobs.
    pub const fn work_ahead(&mut self) {
        self.ahead = true;
    }

    /// Whether [`Self::work_ahead`] was called.
    #[must_use]
    pub const fn works_ahead(&self) -> bool {
        self.ahead
    }

    /// Hands out no more jobs (`true`), or does again. Flush, Stop and Finalize need the decoder
    /// and the images back first: hold, wait until [`Self::has_jobs_out`] is false, call, release.
    pub const fn hold(&mut self, held: bool) {
        self.held = held;
    }

    /// Whether a job was handed out and is not back.
    #[must_use]
    pub const fn has_jobs_out(&self) -> bool {
        self.decoding || self.filling
    }

    /// Takes the oldest packet with the decoder, unless enough pictures wait for an image.
    pub fn begin_decode(&mut self) -> Option<DecodeJob> {
        if self.held
            || !self.started
            || self.failure.is_some()
            || self.decoded.len() >= MAX_DECODED_AHEAD
            || self.inputs.is_empty()
        {
            return None;
        }
        let stream = self.stream.take()?;
        let Some(input) = self.inputs.pop() else {
            self.stream = Some(stream);
            return None;
        };
        self.decoding = true;
        Some(DecodeJob {
            stream,
            input,
            result: Ok(Vec::new()),
        })
    }

    /// Takes back a job of [`Self::begin_decode`].
    pub fn finish_decode(&mut self, job: DecodeJob) {
        self.decoding = false;
        self.stream = Some(job.stream);
        match job.result {
            Ok(decoded) => self.decoded.extend(decoded),
            Err(error) => self.fail(error),
        }
    }

    fn fail(&mut self, error: VideoError) {
        self.counters.decode_errors = self.counters.decode_errors.saturating_add(1);
        self.failure = Some(error);
    }

    /// Pairs the next picture with the image that waited longest.
    pub fn begin_fill(&mut self, release_fence_reached: &dyn Fn(Fence) -> bool) -> FillStep {
        if self.held || self.filling || self.decoded.is_empty() {
            return FillStep::Idle;
        }
        let Some(pos) = self.next_image() else {
            return FillStep::Idle;
        };
        if let Some(fence) = self.images.get(pos).and_then(|i| i.release_fence)
            && !release_fence_reached(fence)
        {
            self.counters.release_fence_waits = self.counters.release_fence_waits.saturating_add(1);
            return FillStep::Blocked(fence);
        }
        let Some((id, target)) = self.images.get(pos).map(|i| (i.id, i.target)) else {
            return FillStep::Idle;
        };
        let Some(frame) = self.decoded.pop_front() else {
            return FillStep::Idle;
        };
        self.filling = true;
        FillStep::Job(FillJob {
            pos,
            id,
            target,
            frame,
        })
    }

    /// Takes back a job of [`Self::begin_fill`] whose bytes are in guest memory, and returns the
    /// increments of the operation syncpoint.
    pub fn finish_fill(&mut self, job: &FillJob, result: Result<(), VideoError>) -> u32 {
        self.filling = false;
        if let Err(error) = result {
            self.fail(error);
            return 0;
        }
        let mut effects = Effects::default();
        self.record_output(job, &mut effects);
        if job.frame.eos && self.released_in_tail && self.idle_stream() {
            // A decoder that ends its stream within the call completes such a release at once.
            effects.syncpoint_increments = effects
                .syncpoint_increments
                .saturating_add(self.complete_images_held().unwrap_or(0));
            self.released_in_tail = false;
        }
        effects.syncpoint_increments
    }

    /// `Stop` (cmd `207`): ends decoding and reaches every fence handed out; the client then
    /// owns every image.
    pub fn stop(&mut self) -> Result<Effects, VideoError> {
        if self.config.is_none() {
            return Err(VideoError::InvalidState);
        }
        self.drop_stream();
        self.outputs.clear();
        let effects = self.complete_handed_out_fences();
        self.started = false;
        self.stream_ended = false;
        Ok(effects)
    }

    fn complete_handed_out_fences(&mut self) -> Effects {
        let mut effects = Effects::default();
        if self.syncpoint.is_some() {
            let missing = self.next_completion.wrapping_sub(self.syncpoint_value);
            if reached(self.next_completion, self.syncpoint_value) {
                effects.syncpoint_increments = missing;
                self.syncpoint_value = self.next_completion;
                self.counters.fences_completed_on_stop = self
                    .counters
                    .fences_completed_on_stop
                    .saturating_add(u64::from(missing));
            }
        }
        for image in &mut self.images {
            image.with_decoder = false;
            image.release_fence = None;
        }
        effects
    }

    /// `Finalize` (cmd `115`): reaches every fence handed out and resets the session. Returns
    /// the increments and the syncpoint to free.
    pub fn finalize(&mut self) -> (Effects, Option<u32>) {
        let effects = self.complete_handed_out_fences();
        let syncpoint = self.syncpoint;
        let counters = self.counters;
        *self = Self::new();
        self.counters = counters;
        (effects, syncpoint)
    }

    /// Returns a consumed [`FrameWrite::bytes`] buffer so the next decoded picture reuses its
    /// backing storage without fresh multi-megabyte allocations.
    pub fn recycle_output_buffer(&mut self, buf: Vec<u8>) {
        self.scratch.recycle_image_buffer(buf);
    }

    /// Flush and Stop cancel stalled work even if the GPU fence is not signaled.
    #[must_use]
    pub fn has_pending_work(&self) -> bool {
        self.started && (!self.inputs.is_empty() || !self.decoded.is_empty())
    }

    /// Re-evaluate pending input when a GPU release completes without a codec request.
    /// No output is consumed here. Only the guest can dequeue a properties record.
    pub fn resume_after_release(
        &mut self,
        reached: &dyn Fn(Fence) -> bool,
        effects: &mut Effects,
    ) -> Result<(), VideoError> {
        if !self.has_pending_work() {
            return Ok(());
        }
        self.pump(reached, effects)
    }

    /// The image the next picture goes to.
    fn next_image(&self) -> Option<usize> {
        let base = self.syncpoint_value;
        self.images
            .iter()
            .enumerate()
            .filter(|(_, i)| i.with_decoder)
            // Earliest completion first. An image released after an end of stream has a fence equal
            // to the current value (distance 0) and is filled first, without an increment; images
            // never wait strictly behind the syncpoint, so the plain distance orders them.
            .min_by_key(|(_, i)| i.completion.wrapping_sub(base))
            .map(|(pos, _)| pos)
    }

    /// Writes decoded frames into every image the decoder may fill, decoding as needed. Ahead of
    /// the calls, others do that, and this only reports what went wrong there.
    fn pump(
        &mut self,
        release_fence_reached: &dyn Fn(Fence) -> bool,
        effects: &mut Effects,
    ) -> Result<(), VideoError> {
        if self.ahead {
            return self.failure.take().map_or(Ok(()), Err);
        }
        loop {
            let Some(pos) = self.next_image() else {
                return Ok(());
            };
            if let Some(fence) = self.images.get(pos).and_then(|i| i.release_fence)
                && !release_fence_reached(fence)
            {
                self.counters.release_fence_waits =
                    self.counters.release_fence_waits.saturating_add(1);
                return Ok(());
            }
            if self.decoded.is_empty() {
                self.decode_next()?;
            }
            let Some((id, target)) = self.images.get(pos).map(|i| (i.id, i.target)) else {
                return Ok(());
            };
            let Some(frame) = self.decoded.pop_front() else {
                return Ok(());
            };
            let job = FillJob {
                pos,
                id,
                target,
                frame,
            };
            if let Some(write) = job.render(&mut self.scratch)? {
                effects.writes.push(write);
            }
            self.record_output(&job, effects);
        }
    }

    /// The image has its picture: gives it to the client.
    fn record_output(&mut self, job: &FillJob, effects: &mut Effects) {
        let Some(config) = self.config else {
            return;
        };
        let Some(image) = self.images.get_mut(job.pos) else {
            return;
        };
        let (picture_width, picture_height) = match &job.frame.picture {
            Some(picture) => (picture.width, picture.height),
            // An end of stream with no picture left reports the configured size.
            None => (config.width, config.height),
        };
        let timestamp_ns = job.frame.timestamp.saturating_mul(1000);
        let mut record = [0_u32; 16];
        record[0] = image.id;
        record[1] = config.width;
        record[2] = config.height;
        record[3] = picture_width;
        record[4] = picture_height;
        record[6] = (timestamp_ns & 0xFFFF_FFFF) as u32;
        record[7] = (timestamp_ns >> 32) as u32;
        record[8] = u32::from(job.frame.eos);
        self.outputs.push_back(record);
        image.with_decoder = false;
        image.release_fence = None;
        // An image released after the end of a stream already has a reached fence.
        if !reached(self.syncpoint_value, image.completion) {
            self.syncpoint_value = self.syncpoint_value.wrapping_add(1);
            effects.syncpoint_increments = effects.syncpoint_increments.saturating_add(1);
        }
        self.counters.frames = self.counters.frames.saturating_add(1);
        if job.frame.eos {
            // Packets of a next stream may be queued behind the end of this one.
            self.stream_ended = self.end_queued;
        }
    }

    /// Decodes queued packets until one yields a picture (or end of stream) or none is left.
    fn decode_next(&mut self) -> Result<(), VideoError> {
        while self.decoded.is_empty() {
            let Some(input) = self.inputs.pop() else {
                return Ok(());
            };
            let Some(stream) = self.stream.as_mut() else {
                return Err(VideoError::InvalidState);
            };
            match stream.decode(&input) {
                Ok(decoded) => self.decoded.extend(decoded),
                Err(error) => {
                    self.counters.decode_errors = self.counters.decode_errors.saturating_add(1);
                    return Err(error);
                }
            }
        }
        Ok(())
    }
}

/// A `Configure` failure with its reason for the log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigureFailure {
    /// Result for the guest.
    pub error: VideoError,
    /// Why.
    pub reason: String,
}

impl ConfigureFailure {
    fn new(error: VideoError, reason: &str) -> Self {
        Self {
            error,
            reason: reason.to_owned(),
        }
    }

    fn backend(first: &BackendError, last: &BackendError) -> Self {
        let reason = if first == last {
            format!("{first}")
        } else {
            format!("{first}; without extradata: {last}")
        };
        Self {
            error: VideoError::NotImplemented,
            reason,
        }
    }
}

#[cfg(test)]
mod reached_tests {
    use super::reached;

    #[test]
    fn reached_is_wrapping_half_range_order() {
        assert!(reached(5, 5));
        assert!(reached(6, 5));
        assert!(!reached(5, 6));
        assert!(reached(2, u32::MAX));
        assert!(reached(0x7FFF_FFFF, 0));
        assert!(!reached(0x8000_0000, 0));
    }
}

#[cfg(test)]
mod state_tests {
    use super::*;
    use crate::backend::PicturePlanes;

    /// Every picture depends on all packets since the key frame, and `held_back` of them stay
    /// inside.
    #[derive(Debug)]
    struct Chained {
        held_back: usize,
        sum: u8,
        inside: VecDeque<Picture>,
    }

    impl StreamDecoder for Chained {
        fn decode(
            &mut self,
            packet: &[u8],
            submission_id: u64,
            out: &mut Vec<Picture>,
        ) -> Result<(), BackendError> {
            let is_key = packet[0] & 1 == 0;
            self.sum = if is_key { 0 } else { self.sum }.wrapping_mul(31) ^ packet[1];
            self.inside.push_back(Picture {
                width: 1,
                height: 1,
                full_range: false,
                submission_id,
                planes: PicturePlanes::Nv12 {
                    y: vec![self.sum],
                    uv: vec![0; 2],
                },
            });
            let ready = self.inside.len().saturating_sub(self.held_back);
            out.extend(self.inside.drain(..ready));
            Ok(())
        }
        fn drain(&mut self, out: &mut Vec<Picture>) -> Result<(), BackendError> {
            out.extend(self.inside.drain(..));
            Ok(())
        }
        fn flush(&mut self) {
            self.inside.clear();
        }
    }

    #[derive(Debug)]
    struct Backend(usize);

    impl VideoBackend for Backend {
        fn name(&self) -> String {
            String::from("test")
        }
        fn open(&self, _: Codec, _: &[u8]) -> Result<Box<dyn StreamDecoder>, BackendError> {
            Ok(Box::new(Chained {
                held_back: self.0,
                sum: 0,
                inside: VecDeque::new(),
            }))
        }
    }

    /// What comes out of a VP8 stream of 100 packets that is saved and loaded before `cut`, by a
    /// decoder that holds back `then` pictures instead of `first`.
    fn pictures(first: usize, then: usize, cut: Option<u64>) -> Vec<(u64, Option<u8>, bool)> {
        let decoder = Backend(first).open(Codec::Vp8, &[]).unwrap();
        let mut stream = Stream::new(decoder, Codec::Vp8, &[]);
        let mut out = Vec::new();
        for id in 0..=100_u64 {
            if cut == Some(id) {
                let mut w = StateWriter::new();
                stream.save(&mut w).unwrap();
                let file = w.finish();
                let mut r = StateReader::new(&file).unwrap();
                r.give::<Arc<dyn VideoBackend>>(Arc::new(Backend(then)));
                stream = Stream::load(&mut r).unwrap();
                // What was loaded is what was saved.
                let mut again = StateWriter::new();
                stream.save(&mut again).unwrap();
                assert_eq!(again.finish(), file);
            }
            let byte = u8::try_from(id).unwrap();
            let input = PendingInput {
                bytes: vec![u8::from(id % 40 != 0), byte.wrapping_mul(7)],
                submission_id: id + 1,
                timestamp: id * 1000,
                eos: id == 100,
            };
            let decoded = stream.decode(&input).unwrap();
            out.extend(decoded.into_iter().map(|d| {
                let picture = d.picture.map(|picture| match picture.planes {
                    PicturePlanes::Nv12 { y, .. } | PicturePlanes::Yuv420 { y, .. } => y[0],
                });
                (d.timestamp, picture, d.eos)
            }));
        }
        out
    }

    #[test]
    fn a_video_goes_on_after_a_save_state_as_if_nothing_had_happened() {
        let all = pictures(3, 3, None);
        assert_eq!(all.len(), 100);
        for cut in [0, 1, 2, 5, 39, 40, 41, 43, 71, 72, 75, 99, 100] {
            assert_eq!(pictures(3, 3, Some(cut)), all, "{cut}");
        }
    }

    #[test]
    fn a_decoder_that_holds_back_more_or_less_gives_every_picture_once() {
        // The end of the stream comes with the last picture, or alone when that is out already.
        let shown = |all: Vec<(u64, Option<u8>, bool)>| -> Vec<(u64, u8)> {
            assert_eq!(all.iter().filter(|(.., eos)| *eos).count(), 1);
            let shown = all.into_iter().filter_map(|(time, y, _)| Some((time, y?)));
            shown.collect()
        };
        let all = shown(pictures(3, 3, None));
        for (first, then) in [(3, 0), (0, 3), (5, 1), (1, 5)] {
            for cut in [2, 40, 57, 100] {
                let after = shown(pictures(first, then, Some(cut)));
                assert_eq!(after, all, "{first} {then} {cut}");
            }
        }
    }
}
