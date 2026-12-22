//! Session protocol tests over a synthetic backend; each Vibeden video bug has a case here.

use std::cell::Cell;
use std::sync::{Arc, Mutex};

use crate::backend::{BackendError, Picture, PicturePlanes, StreamDecoder, VideoBackend};
use crate::codec::Codec;
use crate::layout::ImageLayout;
use crate::session::{
    Effects, Fence, ImageTarget, VideoConfig, VideoError, VideoInit, VideoSession,
};

const TM: u64 = 0x10_0000;
const SYNCPOINT: u32 = 7;
const START_VALUE: u32 = 100;

/// Log of what the synthetic decoder was asked to do.
#[derive(Debug, Default)]
struct Calls {
    packets: Vec<Vec<u8>>,
    drains: u32,
    flushes: u32,
    opened: Vec<(Codec, Vec<u8>)>,
}

/// One 4x2 picture per packet, luma = first byte; `delay` pictures are held back until more
/// input or a drain (reordering codecs). A packet starting with `0xEE` is rejected.
#[derive(Debug)]
struct FakeDecoder {
    delay: usize,
    held: Vec<Picture>,
    calls: Arc<Mutex<Calls>>,
}

fn picture(value: u8, id: u64) -> Picture {
    Picture {
        width: 4,
        height: 2,
        full_range: true,
        submission_id: id,
        planes: PicturePlanes::Yuv420 {
            y: vec![value; 8],
            u: vec![128; 2],
            v: vec![128; 2],
        },
    }
}

impl StreamDecoder for FakeDecoder {
    fn decode(
        &mut self,
        packet: &[u8],
        id: u64,
        out: &mut Vec<Picture>,
    ) -> Result<(), BackendError> {
        self.calls.lock().unwrap().packets.push(packet.to_vec());
        if packet.first() == Some(&0xEE) {
            return Err(BackendError::InvalidData("bad".into()));
        }
        self.held
            .push(picture(packet.first().copied().unwrap_or(0), id));
        while self.held.len() > self.delay {
            out.push(self.held.remove(0));
        }
        Ok(())
    }

    fn drain(&mut self, out: &mut Vec<Picture>) -> Result<(), BackendError> {
        self.calls.lock().unwrap().drains += 1;
        out.append(&mut self.held);
        Ok(())
    }

    fn flush(&mut self) {
        self.calls.lock().unwrap().flushes += 1;
        self.held.clear();
    }
}

#[derive(Debug, Default)]
struct FakeBackend {
    delay: usize,
    refuse_extradata: bool,
    fail_plain: bool,
    calls: Arc<Mutex<Calls>>,
}

impl VideoBackend for FakeBackend {
    fn name(&self) -> String {
        "fake".into()
    }

    fn open(&self, codec: Codec, extradata: &[u8]) -> Result<Box<dyn StreamDecoder>, BackendError> {
        self.calls
            .lock()
            .unwrap()
            .opened
            .push((codec, extradata.to_vec()));
        if codec == Codec::Hevc {
            return Err(BackendError::Unavailable("hevc".into()));
        }
        if self.refuse_extradata && !extradata.is_empty() {
            return Err(BackendError::InvalidData("extradata".into()));
        }
        if self.fail_plain && extradata.is_empty() {
            return Err(BackendError::Unavailable("plain".into()));
        }
        Ok(Box::new(FakeDecoder {
            delay: self.delay,
            held: Vec::new(),
            calls: Arc::clone(&self.calls),
        }))
    }
}

fn nv12_layout(width: u32, height: u32) -> ImageLayout {
    let mut pref = [0_u32; 16];
    pref[1] = 1;
    pref[2] = (width - 1) | ((height - 1) << 16);
    ImageLayout::from_preference(&pref, 4).unwrap()
}

const fn config() -> VideoConfig {
    VideoConfig {
        width: 4,
        height: 2,
        frame_rate: 30,
        input_capacity: 0x1000,
    }
}

/// Harness: a session plus the guest-visible syncpoint it drives.
struct Rig {
    session: VideoSession,
    backend: FakeBackend,
    syncpoint: u32,
    writes: Vec<(u64, u8)>,
}

impl Rig {
    fn with_backend(backend: FakeBackend, images: u32) -> Self {
        let mut rig = Self {
            session: VideoSession::new(),
            backend,
            syncpoint: START_VALUE,
            writes: Vec::new(),
        };
        rig.session
            .initialize(
                VideoInit {
                    memory_size: TM,
                    codec: 1,
                },
                TM,
            )
            .unwrap();
        assert_eq!(
            rig.session
                .configure(config(), b"video/av1\0", &rig.backend),
            Ok(Codec::Av1)
        );
        for i in 0..images {
            let fence = rig.register(10 + i).unwrap();
            assert_eq!(
                fence,
                Fence {
                    syncpoint: SYNCPOINT,
                    value: START_VALUE + 1 + i
                }
            );
        }
        rig
    }

    fn new(images: u32) -> Self {
        Self::with_backend(FakeBackend::default(), images)
    }

    fn register(&mut self, id: u32) -> Result<Fence, VideoError> {
        let target = ImageTarget {
            layout: nv12_layout(4, 2),
            address: u64::from(id) << 20,
        };
        let mut alloc = || Some((SYNCPOINT, START_VALUE));
        self.session.register_image(id, target, &mut alloc)
    }

    fn apply(&mut self, effects: Effects) {
        for write in effects.writes {
            self.writes.push((write.address >> 20, write.bytes[0]));
        }
        self.syncpoint = self.syncpoint.wrapping_add(effects.syncpoint_increments);
    }

    fn submit(&mut self, bytes: &[u8], ts: u64) -> Result<u64, VideoError> {
        let mut effects = Effects::default();
        let result = self
            .session
            .submit(bytes, ts, bytes.is_empty(), TM, &|_| true, &mut effects);
        self.apply(effects);
        result
    }

    fn release(&mut self, id: u32) -> Result<u32, VideoError> {
        self.release_with(id, None, &|_| true)
    }

    fn release_with(
        &mut self,
        id: u32,
        fence: Option<Fence>,
        reached: &dyn Fn(Fence) -> bool,
    ) -> Result<u32, VideoError> {
        let mut effects = Effects::default();
        let result = self.session.release_image(id, fence, reached, &mut effects);
        self.apply(effects);
        result.map(|f| f.value)
    }

    fn output(&mut self) -> Result<[u32; 16], VideoError> {
        let mut effects = Effects::default();
        let result = self.session.take_output(&|_| true, &mut effects);
        self.apply(effects);
        result
    }

    /// Image id, eos flag and timestamp (ns) of every output ready now.
    fn drain_outputs(&mut self) -> Vec<(u32, u32, u64)> {
        std::iter::from_fn(|| self.output().ok())
            .map(|r| (r[0], r[8], u64::from(r[6]) | (u64::from(r[7]) << 32)))
            .collect()
    }

    fn reached(&self, value: u32) -> bool {
        self.syncpoint.wrapping_sub(value) < 0x8000_0000
    }
}

#[test]
fn frames_fill_images_in_fence_order_and_reach_their_fences() {
    let mut rig = Rig::new(2);
    assert_eq!(rig.session.syncpoint(), Some(SYNCPOINT));
    rig.session.start().unwrap();
    assert_eq!(rig.submit(&[1, 0, 0], 5), Ok(3));
    assert_eq!(rig.writes, [(10, 1)]);
    assert!(rig.reached(101) && !rig.reached(102));
    assert_eq!(rig.submit(&[2], 6), Ok(1));
    assert_eq!(rig.writes, [(10, 1), (11, 2)]);
    // No image left: the third packet waits.
    assert_eq!(rig.submit(&[3], 7), Ok(1));
    assert_eq!(rig.writes.len(), 2);
    let record = rig.output().unwrap();
    assert_eq!(&record[..9], &[10, 4, 2, 4, 2, 0, 5000, 0, 0]);
    assert_eq!(rig.drain_outputs(), [(11, 0, 6000)]);
    // Giving image 10 back gets a fresh fence and the waiting frame.
    assert_eq!(rig.release(10), Ok(103));
    assert_eq!(rig.writes.last(), Some(&(10, 3)));
    assert!(rig.reached(103));
    assert_eq!(rig.session.counters().frames, 3);
    assert_eq!(
        rig.output(),
        Ok({
            let mut r = [0; 16];
            r[..9].copy_from_slice(&[10, 4, 2, 4, 2, 0, 7000, 0, 0]);
            r
        })
    );
    assert_eq!(rig.output(), Err(VideoError::NoOutput));
}

#[test]
fn releasing_an_image_the_decoder_holds_keeps_its_fence() {
    // FE temple: repeated idle releases minted fences the syncpoint never reached.
    let mut rig = Rig::new(2);
    rig.session.start().unwrap();
    for _ in 0..1000 {
        assert_eq!(rig.release(11), Ok(102));
    }
    assert_eq!(rig.session.counters().idle_releases, 1000);
    rig.submit(&[1], 0).unwrap();
    rig.submit(&[2], 0).unwrap();
    assert!(rig.reached(102));
}

#[test]
fn flush_and_start_loop_without_drifting_fences() {
    // FE temple: a looping clip runs Flush -> Start -> Submit forever.
    let mut rig = Rig::new(2);
    rig.session.start().unwrap();
    for round in 0..200_u32 {
        rig.submit(&[1], 0).unwrap();
        rig.submit(&[2], 0).unwrap();
        rig.submit(&[3], 0).unwrap();
        // Only the first output is fetched; Flush gives the other image back.
        let consumed = rig.output().unwrap()[0];
        rig.session.flush().unwrap();
        rig.session.start().unwrap();
        let fence = rig.release(consumed).unwrap();
        assert!(!rig.reached(fence));
        // Exactly the two decoder-held images are outstanding: no hole, no runaway value.
        assert_eq!(fence.wrapping_sub(rig.syncpoint), 2, "round {round}");
    }
    let calls = rig.backend.calls.lock().unwrap();
    assert_eq!(calls.flushes, 200);
}

#[test]
fn a_flush_drops_queued_input_and_decoded_pictures() {
    // FE: frames and EOS of the previous movie leaked into the next.
    let mut rig = Rig::with_backend(
        FakeBackend {
            delay: 1,
            ..FakeBackend::default()
        },
        1,
    );
    rig.session.start().unwrap();
    rig.submit(&[1], 1).unwrap();
    rig.submit(&[2], 2).unwrap();
    rig.submit(&[3], 3).unwrap();
    rig.submit(&[], 4).unwrap();
    assert_eq!(rig.drain_outputs(), [(10, 0, 1000)]);
    rig.session.flush().unwrap();
    rig.session.start().unwrap();
    rig.release(10).unwrap();
    rig.submit(&[9], 9).unwrap();
    rig.submit(&[], 10).unwrap();
    // Only the new movie's picture, carrying its own end of stream.
    assert_eq!(rig.drain_outputs(), [(10, 1, 9000)]);
    assert_eq!(rig.writes.last(), Some(&(10, 9)));
}

#[test]
fn the_last_picture_carries_the_end_of_stream() {
    // Bananza: an extra empty 0x0 frame after the last picture broke the loop.
    let mut rig = Rig::with_backend(
        FakeBackend {
            delay: 2,
            ..FakeBackend::default()
        },
        4,
    );
    rig.session.start().unwrap();
    for (i, v) in [1_u8, 2, 3].iter().enumerate() {
        rig.submit(&[*v], i as u64).unwrap();
    }
    rig.submit(&[], 3).unwrap();
    let out = rig.drain_outputs();
    assert_eq!(out, [(10, 0, 0), (11, 0, 1000), (12, 1, 2000)]);
    assert_eq!(rig.backend.calls.lock().unwrap().drains, 1);
    // An end of stream with nothing left reports the configured size with no write.
    let writes = rig.writes.len();
    rig.submit(&[], 4).unwrap();
    let record = rig.output().unwrap();
    assert_eq!(&record[..9], &[13, 4, 2, 4, 2, 0, 4000, 0, 1]);
    assert_eq!(rig.writes.len(), writes);
}

#[test]
fn releases_after_the_end_of_stream_complete_at_once_and_the_movie_loops() {
    // Bananza tutorial panel / Ocarina opening: images released after the end were waited on.
    let mut rig = Rig::new(2);
    rig.session.start().unwrap();
    for loop_index in 0..50_u8 {
        rig.submit(&[loop_index], 0).unwrap();
        rig.submit(&[], 1).unwrap();
        // The picture, then the bare end of stream (nothing was left to carry it).
        let out = rig.drain_outputs();
        assert_eq!(
            out.iter().map(|o| o.1).collect::<Vec<_>>(),
            [0, 1],
            "loop {loop_index}"
        );
        // Both images come back after the end: their fences are reached immediately.
        for id in [10, 11] {
            let fence = rig.release(id).unwrap();
            assert!(rig.reached(fence), "loop {loop_index} image {id}");
        }
        // The next loop still gets its frame.
        assert_eq!(rig.writes.last().map(|w| w.1), Some(loop_index));
    }
    assert!(rig.session.counters().immediate_releases >= 50);
    // A stream that restarts fills images whose fences were already reached, with no increment.
    let before = rig.syncpoint;
    rig.submit(&[200], 0).unwrap();
    assert_eq!(rig.writes.last().map(|w| w.1), Some(200));
    assert_eq!(rig.syncpoint, before);
}

#[test]
fn stop_reaches_every_fence_handed_out_and_releases_then_complete() {
    // Bananza: the movie player waited on its fences after closing the menu.
    let mut rig = Rig::new(3);
    rig.session.start().unwrap();
    rig.submit(&[1], 0).unwrap();
    let effects = rig.session.stop().unwrap();
    assert_eq!(effects.syncpoint_increments, 2);
    rig.apply(effects);
    assert!(rig.reached(103));
    assert_eq!(rig.session.counters().fences_completed_on_stop, 2);
    // Stopped: a release completes at once, at the current value.
    assert_eq!(rig.release(10), Ok(103));
    assert_eq!(rig.submit(&[2], 0), Err(VideoError::InvalidState));
    // A stopped decoder starts again; the released image fills, the others are the client's.
    rig.session.start().unwrap();
    rig.submit(&[2], 0).unwrap();
    assert_eq!(rig.writes.last(), Some(&(10, 2)));
    assert_eq!(rig.release(11), Ok(104));
    rig.submit(&[3], 0).unwrap();
    assert!(rig.reached(104));
    // Finalize completes the rest and hands the syncpoint back.
    rig.release(12).unwrap();
    let (effects, syncpoint) = rig.session.finalize();
    assert_eq!(syncpoint, Some(SYNCPOINT));
    assert_eq!(effects.syncpoint_increments, 1);
    assert!(!rig.session.configured());
    assert_eq!(rig.session.syncpoint(), None);
}

#[test]
fn an_image_is_written_only_after_its_release_fence() {
    // Vibeden wrote anyway after 100 ms; here the frame waits for the fence.
    let mut rig = Rig::new(1);
    rig.session.start().unwrap();
    rig.submit(&[1], 0).unwrap();
    rig.output().unwrap();
    let gpu = Cell::new(false);
    let client_fence = Fence {
        syncpoint: 3,
        value: 50,
    };
    let reached = |f: Fence| f == client_fence && gpu.get();
    rig.release_with(10, Some(client_fence), &reached).unwrap();
    let mut effects = Effects::default();
    rig.session
        .submit(&[2], 0, false, TM, &reached, &mut effects)
        .unwrap();
    assert_eq!(effects.writes, []);
    assert!(rig.session.counters().release_fence_waits >= 1);
    gpu.set(true);
    let mut effects = Effects::default();
    assert_eq!(
        rig.session
            .take_output(&reached, &mut effects)
            .map(|r| r[0]),
        Ok(10)
    );
    assert_eq!(effects.writes.len(), 1);
    assert_eq!(effects.syncpoint_increments, 1);
}

#[test]
fn a_full_input_queue_is_busy_and_signals_room_again() {
    let mut rig = Rig::new(1);
    rig.session.start().unwrap();
    rig.submit(&[1], 0).unwrap();
    for i in 0..24 {
        assert_eq!(rig.submit(&[2], i), Ok(1), "{i}");
    }
    assert!(!rig.session.has_input_room(TM));
    assert_eq!(rig.submit(&[3], 99), Err(VideoError::Busy));
    assert_eq!(rig.session.counters().busy, 1);
    rig.output().unwrap();
    rig.release(10).unwrap();
    assert!(rig.session.has_input_room(TM));
}

#[test]
fn rejected_bitstreams_and_sizes() {
    let mut rig = Rig::new(1);
    assert_eq!(rig.submit(&[1], 0), Err(VideoError::InvalidState));
    rig.session.start().unwrap();
    assert_eq!(rig.submit(&[0; 0x1001], 0), Err(VideoError::InvalidSize));
    let mut effects = Effects::default();
    assert_eq!(
        rig.session
            .submit(&[1], 0, true, TM, &|_| true, &mut effects),
        Err(VideoError::InvalidSize)
    );
    assert_eq!(rig.submit(&[0xEE], 0), Err(VideoError::InvalidArgument));
    assert_eq!(rig.session.counters().decode_errors, 1);
    // The decoder carries on after a bad packet.
    assert_eq!(rig.submit(&[4], 0), Ok(1));
    assert_eq!(rig.writes, [(10, 4)]);
}

#[test]
fn image_registration_rules() {
    let mut session = VideoSession::new();
    let target = ImageTarget {
        layout: nv12_layout(4, 2),
        address: 0,
    };
    let mut alloc = || Some((SYNCPOINT, 0));
    assert_eq!(
        session.register_image(1, target, &mut alloc),
        Err(VideoError::InvalidState)
    );
    let mut rig = Rig::new(0);
    assert_eq!(rig.session.start(), Err(VideoError::InvalidState));
    let max_images = u32::try_from(crate::session::MAX_IMAGES).unwrap();
    for id in 0..max_images {
        rig.register(id).unwrap();
    }
    assert_eq!(rig.register(max_images), Err(VideoError::OutOfResource));
    assert_eq!(rig.session.unregister_image(3), Ok(()));
    assert_eq!(rig.session.unregister_image(3), Err(VideoError::NotFound));
    assert_eq!(rig.register(0), Err(VideoError::InvalidState));
    let small = ImageTarget {
        layout: nv12_layout(2, 2),
        address: 0,
    };
    let mut alloc = || Some((SYNCPOINT, 0));
    assert_eq!(
        rig.session
            .register_image(max_images + 1, small, &mut alloc),
        Err(VideoError::InvalidSize)
    );
    rig.session.start().unwrap();
    assert_eq!(rig.register(max_images + 1), Err(VideoError::InvalidState));
    assert_eq!(
        rig.session.unregister_image(1),
        Err(VideoError::InvalidState)
    );
    assert_eq!(rig.release(99), Err(VideoError::NotFound));
    let mut fresh = Rig::new(0);
    let mut none = || None;
    let target = ImageTarget {
        layout: nv12_layout(4, 2),
        address: 0,
    };
    assert_eq!(
        fresh.session.register_image(1, target, &mut none),
        Err(VideoError::OutOfResource)
    );
}

#[test]
fn configure_picks_the_codec_by_name_or_extradata() {
    let backend = FakeBackend {
        refuse_extradata: true,
        ..FakeBackend::default()
    };
    let mut session = VideoSession::new();
    assert_eq!(
        session
            .configure(config(), b"video/avc", &backend)
            .unwrap_err()
            .error,
        VideoError::InvalidState
    );
    assert_eq!(
        session.initialize(
            VideoInit {
                memory_size: TM,
                codec: 0
            },
            TM + 1
        ),
        Err(VideoError::InvalidSize)
    );
    assert_eq!(
        session.initialize(
            VideoInit {
                memory_size: 0,
                codec: 0
            },
            0
        ),
        Err(VideoError::InvalidSize)
    );
    session
        .initialize(
            VideoInit {
                memory_size: TM,
                codec: 0,
            },
            TM,
        )
        .unwrap();
    assert_eq!(
        session.initialize(
            VideoInit {
                memory_size: TM,
                codec: 0
            },
            TM
        ),
        Err(VideoError::InvalidState)
    );
    let failure = session
        .configure(config(), b"video/hevc\0", &backend)
        .unwrap_err();
    assert_eq!(failure.error, VideoError::NotImplemented);
    assert!(failure.reason.contains("hevc"), "{}", failure.reason);
    assert_eq!(
        session
            .configure(config(), b"video/xyz", &backend)
            .unwrap_err()
            .error,
        VideoError::NotImplemented
    );
    let big = VideoConfig {
        input_capacity: 0x20_0000,
        ..config()
    };
    assert_eq!(
        session
            .configure(big, b"video/vp9", &backend)
            .unwrap_err()
            .error,
        VideoError::InvalidSize
    );
    // Extradata the decoder refuses falls back to an open without it.
    let sps = [0, 0, 0, 1, 0x67, 0x42];
    assert_eq!(session.configure(config(), &sps, &backend), Ok(Codec::H264));
    assert_eq!(session.codec(), Some(Codec::H264));
    assert_eq!(
        backend
            .calls
            .lock()
            .unwrap()
            .opened
            .iter()
            .map(|o| (o.0, o.1.len()))
            .collect::<Vec<_>>(),
        [(Codec::Hevc, 0), (Codec::H264, 6), (Codec::H264, 0)]
    );
    assert_eq!(
        session
            .configure(config(), b"video/vp9", &backend)
            .unwrap_err()
            .error,
        VideoError::InvalidState
    );
    // An empty name selects H.264 for a codec-0 initialization only.
    let mut empty = VideoSession::new();
    empty
        .initialize(
            VideoInit {
                memory_size: TM,
                codec: 0,
            },
            TM,
        )
        .unwrap();
    assert_eq!(empty.configure(config(), b"", &backend), Ok(Codec::H264));
    let mut empty1 = VideoSession::new();
    empty1
        .initialize(
            VideoInit {
                memory_size: TM,
                codec: 1,
            },
            TM,
        )
        .unwrap();
    assert_eq!(
        empty1.configure(config(), b"", &backend).unwrap_err().error,
        VideoError::NotImplemented
    );
}

#[test]
fn h264_input_is_rewritten_to_annex_b() {
    let backend = FakeBackend::default();
    let mut session = VideoSession::new();
    session
        .initialize(
            VideoInit {
                memory_size: TM,
                codec: 0,
            },
            TM,
        )
        .unwrap();
    session
        .configure(config(), b"video/avc\0", &backend)
        .unwrap();
    let mut alloc = || Some((SYNCPOINT, 0));
    let target = ImageTarget {
        layout: nv12_layout(4, 2),
        address: 0,
    };
    session.register_image(1, target, &mut alloc).unwrap();
    session.start().unwrap();
    let mut effects = Effects::default();
    session
        .submit(
            &[0, 0, 0, 2, 0xAB, 0xCD],
            0,
            false,
            TM,
            &|_| true,
            &mut effects,
        )
        .unwrap();
    assert_eq!(
        backend.calls.lock().unwrap().packets,
        [vec![0, 0, 0, 1, 0xAB, 0xCD]]
    );
}

#[test]
fn eos_retires_unused_acquires_but_preserves_the_client_read_fence() {
    let mut rig = Rig::new(3);
    rig.session.start().unwrap();
    rig.submit(&[7], 0).unwrap();
    rig.submit(&[], 1).unwrap();
    rig.drain_outputs();
    let fence = Fence {
        syncpoint: 3,
        value: 9,
    };
    assert_eq!(rig.release_with(10, Some(fence), &|_| false), Ok(103));
    assert!(rig.reached(103));
    let mut effects = Effects::default();
    rig.session
        .submit(&[8], 2, false, TM, &|_| false, &mut effects)
        .unwrap();
    assert_eq!(effects.writes, []);
    assert_eq!(rig.output().unwrap()[0], 10);
    assert_eq!(rig.writes.last(), Some(&(10, 8)));
}

#[test]
fn an_avcc_record_reaches_the_decoder_as_annex_b() {
    let backend = FakeBackend::default();
    let mut session = VideoSession::new();
    session
        .initialize(
            VideoInit {
                memory_size: TM,
                codec: 0,
            },
            TM,
        )
        .unwrap();
    let record = [1, 0x42, 0, 0x1E, 0xFF, 0xE1, 0, 2, 0x67, 0xA, 1, 0, 1, 0x68];
    assert_eq!(
        session.configure(config(), &record, &backend),
        Ok(Codec::H264)
    );
    assert_eq!(
        backend.calls.lock().unwrap().opened,
        [(Codec::H264, vec![0, 0, 0, 1, 0x67, 0xA, 0, 0, 0, 1, 0x68])]
    );
}

#[test]
fn other_codecs_get_their_packets_unchanged() {
    let mut rig = Rig::new(1);
    rig.session.start().unwrap();
    rig.submit(&[0, 0, 0, 2, 0xAB, 0xCD], 0).unwrap();
    assert_eq!(
        rig.backend.calls.lock().unwrap().packets,
        [vec![0, 0, 0, 2, 0xAB, 0xCD]]
    );
}

#[test]
fn sizes_at_the_limits_are_accepted() {
    // Input capacity equal to the work memory, and a packet of exactly the capacity.
    let backend = FakeBackend::default();
    let mut session = VideoSession::new();
    session
        .initialize(
            VideoInit {
                memory_size: 0x1000,
                codec: 1,
            },
            0x1000,
        )
        .unwrap();
    assert!(!session.configured());
    session.configure(config(), b"video/av1", &backend).unwrap();
    assert!(session.configured());
    // A larger image than the stream is fine.
    let mut alloc = || Some((SYNCPOINT, 0));
    let big = ImageTarget {
        layout: nv12_layout(8, 4),
        address: 0,
    };
    session.register_image(1, big, &mut alloc).unwrap();
    session.start().unwrap();
    let mut effects = Effects::default();
    assert_eq!(
        session.submit(&[1; 0x1000], 0, false, 0x1000, &|_| true, &mut effects),
        Ok(0x1000)
    );
    assert_eq!(effects.writes.len(), 1);
}

#[test]
fn configure_reports_both_backend_failures() {
    let backend = FakeBackend {
        refuse_extradata: true,
        fail_plain: true,
        ..FakeBackend::default()
    };
    let mut session = VideoSession::new();
    session
        .initialize(
            VideoInit {
                memory_size: TM,
                codec: 0,
            },
            TM,
        )
        .unwrap();
    let failure = session
        .configure(config(), &[0, 0, 0, 1, 0x67, 0x42], &backend)
        .unwrap_err();
    assert_eq!(failure.error, VideoError::NotImplemented);
    assert!(
        failure.reason.contains("extradata") && failure.reason.contains("; without extradata: "),
        "{}",
        failure.reason
    );
    let single = session
        .configure(config(), b"video/hevc", &backend)
        .unwrap_err();
    assert!(
        !single.reason.contains("without extradata"),
        "{}",
        single.reason
    );
    assert_eq!(crate::backend::NoBackend.name(), "none");
    assert!(
        crate::backend::NoBackend
            .open(Codec::Vp9, &[])
            .unwrap_err()
            .to_string()
            .contains("VP9")
    );
}

#[test]
fn timestamps_above_32_bits_of_nanoseconds_reach_the_high_word() {
    let mut rig = Rig::new(1);
    rig.session.start().unwrap();
    // 5 s in microseconds is 5e9 ns: past 2^32.
    rig.submit(&[1], 5_000_000).unwrap();
    let record = rig.output().unwrap();
    let ns: u64 = 5_000_000_000;
    assert_eq!(
        (record[6], record[7]),
        ((ns & 0xFFFF_FFFF) as u32, (ns >> 32) as u32)
    );
}

#[test]
fn a_reached_image_is_filled_before_a_pending_one() {
    let mut rig = Rig::with_backend(
        FakeBackend {
            delay: 1,
            ..FakeBackend::default()
        },
        2,
    );
    rig.session.start().unwrap();
    rig.submit(&[1], 0).unwrap();
    rig.submit(&[2], 1).unwrap();
    rig.submit(&[], 2).unwrap();
    // Both images hold output (the second with the end of stream); the client owns them.
    assert_eq!(
        rig.drain_outputs().iter().map(|o| o.1).collect::<Vec<_>>(),
        [0, 1]
    );
    // After the end: image 10 completes at once and goes back to the decoder.
    let reached_fence = rig.release(10).unwrap();
    assert!(rig.reached(reached_fence));
    // A new stream starts (its first picture still in the decoder); image 11 comes back
    // with a pending fence.
    rig.submit(&[3], 3).unwrap();
    let pending = rig.release(11).unwrap();
    assert!(!rig.reached(pending));
    let before = rig.syncpoint;
    rig.submit(&[4], 4).unwrap();
    rig.submit(&[5], 5).unwrap();
    // Picture 3 goes to the reached image without an increment, picture 4 to the pending one.
    assert_eq!(&rig.writes[rig.writes.len() - 2..], &[(10, 3), (11, 4)]);
    assert_eq!(rig.syncpoint, before.wrapping_add(1));
    assert!(rig.reached(pending));
}

#[test]
fn pending_work_resumes_when_the_release_fence_passes() {
    let mut rig = Rig::new(1);
    assert!(!rig.session.has_pending_work());
    rig.session.start().unwrap();
    assert!(!rig.session.has_pending_work());
    rig.submit(&[1], 0).unwrap();
    rig.output().unwrap();
    let gpu = Cell::new(false);
    let client = Fence {
        syncpoint: 3,
        value: 1,
    };
    let reached = |f: Fence| f != client || gpu.get();
    rig.release_with(10, Some(client), &reached).unwrap();
    let mut effects = Effects::default();
    rig.session
        .submit(&[2], 0, false, TM, &reached, &mut effects)
        .unwrap();
    assert_eq!(effects.writes, []);
    assert!(rig.session.has_pending_work());
    // Nothing to do while the fence has not passed.
    rig.session
        .resume_after_release(&reached, &mut effects)
        .unwrap();
    assert_eq!(effects.writes, []);
    gpu.set(true);
    rig.session
        .resume_after_release(&reached, &mut effects)
        .unwrap();
    assert_eq!(effects.writes.len(), 1);
    assert_eq!(effects.syncpoint_increments, 1);
    assert!(!rig.session.has_pending_work());
    // A decoded picture waiting for an image is pending work too.
    let mut rig = Rig::with_backend(
        FakeBackend {
            delay: 0,
            ..FakeBackend::default()
        },
        1,
    );
    rig.session.start().unwrap();
    rig.submit(&[1], 0).unwrap();
    rig.submit(&[2], 0).unwrap();
    assert!(rig.session.has_pending_work());
    // Stopped: nothing is pending, whatever is queued.
    let stopped = rig.session.stop().unwrap();
    rig.apply(stopped);
    assert!(!rig.session.has_pending_work());
    let mut effects = Effects::default();
    rig.session
        .resume_after_release(&|_| true, &mut effects)
        .unwrap();
    assert_eq!(effects, Effects::default());
}

#[test]
fn old_timestamps_are_forgotten_past_the_limit() {
    // A decoder that holds every picture until the end, like hidden frames never output.
    let mut rig = Rig::with_backend(
        FakeBackend {
            delay: 1000,
            ..FakeBackend::default()
        },
        1,
    );
    rig.session.start().unwrap();
    for i in 0..70_u64 {
        rig.submit(&[1], 1000 + i).unwrap();
    }
    rig.submit(&[], 9999).unwrap();
    let mut stamps = Vec::new();
    while let Ok(record) = rig.output() {
        stamps.push(u64::from(record[6]) | (u64::from(record[7]) << 32));
        rig.release(10).unwrap();
    }
    assert_eq!(stamps.len(), 70);
    // The six oldest ids fell out of the 64-entry map and take the end-of-stream input's time.
    assert!(
        stamps[..6].iter().all(|&t| t == 9_999_000),
        "{:?}",
        &stamps[..8]
    );
    assert_eq!(stamps[6], 1_006_000);
    assert_eq!(stamps[69], 1_069_000);
}
