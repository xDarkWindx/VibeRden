//! Loopback-only TCP frame & live input transport (`--frame-tcp`) compatible with `front-gui`.
//!
//! Wire framing (little-endian):
//! - Outbound `VRFR` (36-byte header + `width * height * 4` RGBA bytes):
//!   `magic[4] = b"VRFR"`, `width: u32`, `height: u32`, `frame_index: u64`, `steps: u64`,
//!   `draws_3d: u32`, `clears_3d: u32`.
//! - Inbound `VRIN` (28 bytes):
//!   `magic[4] = b"VRIN"`, `buttons: u64`, `left_x: i32`, `left_y: i32`, `right_x: i32`, `right_y: i32`.
//! - Inbound `VRKB` (44 bytes):
//!   `magic[4] = b"VRKB"`, `modifier: u64`, `keys: [u64; 4]`.

use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

use viberden_hos::{HidInputSample, HidKeyboardSample};

/// Byte size of an outbound `VRFR` frame header (`36` bytes).
pub(crate) const VRFR_HEADER_SIZE: usize = 36;
/// Byte size of an inbound `VRIN` controller packet (`28` bytes).
pub(crate) const VRIN_PACKET_SIZE: usize = 28;
/// Byte size of an inbound `VRKB` keyboard packet (`44` bytes).
pub(crate) const VRKB_PACKET_SIZE: usize = 44;

const MAX_INBOUND_RING_BYTES: usize = 4096;

/// Outbound `VRFR` frame metadata header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrameStreamHeader {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) frame_index: u64,
    pub(crate) steps: u64,
    pub(crate) draws_3d: u32,
    pub(crate) clears_3d: u32,
}

/// Decoded inbound control/input packet from `front-gui`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InboundInputPacket {
    Npad(HidInputSample),
    Keyboard(HidKeyboardSample),
}

/// Validates that `raw` parses as a loopback `SocketAddr` (`127.0.0.1:<port>` or `[::1]:<port>`).
pub(crate) fn parse_loopback_frame_addr(raw: &str) -> Result<SocketAddr, String> {
    let addr: SocketAddr = raw.parse().map_err(|_| {
        format!("invalid `--frame-tcp` address `{raw}` (expected loopback ip:port)")
    })?;
    if !addr.ip().is_loopback() {
        return Err(format!(
            "`--frame-tcp` must use a loopback address (127.0.0.1 or ::1), got `{raw}`"
        ));
    }
    Ok(addr)
}

/// Encodes a 36-byte `VRFR` header in little-endian wire format.
#[must_use]
pub(crate) fn encode_vrfr_header(hdr: FrameStreamHeader) -> [u8; VRFR_HEADER_SIZE] {
    let mut out = [0_u8; VRFR_HEADER_SIZE];
    out[0..4].copy_from_slice(b"VRFR");
    out[4..8].copy_from_slice(&hdr.width.to_le_bytes());
    out[8..12].copy_from_slice(&hdr.height.to_le_bytes());
    out[12..20].copy_from_slice(&hdr.frame_index.to_le_bytes());
    out[20..28].copy_from_slice(&hdr.steps.to_le_bytes());
    out[28..32].copy_from_slice(&hdr.draws_3d.to_le_bytes());
    out[32..36].copy_from_slice(&hdr.clears_3d.to_le_bytes());
    out
}

/// Decodes a 28-byte `VRIN` packet into [`HidInputSample`].
#[must_use]
pub(crate) fn decode_vrin_packet(bytes: &[u8]) -> Option<HidInputSample> {
    if bytes.len() < VRIN_PACKET_SIZE || bytes.get(0..4) != Some(b"VRIN".as_slice()) {
        return None;
    }
    Some(HidInputSample {
        buttons: u64::from_le_bytes(bytes.get(4..12)?.try_into().ok()?),
        left_x: i32::from_le_bytes(bytes.get(12..16)?.try_into().ok()?),
        left_y: i32::from_le_bytes(bytes.get(16..20)?.try_into().ok()?),
        right_x: i32::from_le_bytes(bytes.get(20..24)?.try_into().ok()?),
        right_y: i32::from_le_bytes(bytes.get(24..28)?.try_into().ok()?),
    })
}

/// Decodes a 44-byte `VRKB` packet into [`HidKeyboardSample`].
#[must_use]
pub(crate) fn decode_vrkb_packet(bytes: &[u8]) -> Option<HidKeyboardSample> {
    if bytes.len() < VRKB_PACKET_SIZE || bytes.get(0..4) != Some(b"VRKB".as_slice()) {
        return None;
    }
    let modifier = u64::from_le_bytes(bytes.get(4..12)?.try_into().ok()?);
    let keys = [
        u64::from_le_bytes(bytes.get(12..20)?.try_into().ok()?),
        u64::from_le_bytes(bytes.get(20..28)?.try_into().ok()?),
        u64::from_le_bytes(bytes.get(28..36)?.try_into().ok()?),
        u64::from_le_bytes(bytes.get(36..44)?.try_into().ok()?),
    ];
    Some(HidKeyboardSample { modifier, keys })
}

/// Non-blocking loopback TCP client for streaming `VRFR` frames and receiving `VRIN`/`VRKB`.
pub(crate) struct FrameStreamClient {
    stream: TcpStream,
    rx_buf: Vec<u8>,
    latest_npad: Option<HidInputSample>,
    latest_keyboard: Option<HidKeyboardSample>,
}

impl FrameStreamClient {
    /// Connects to a loopback `front-gui` frame server with a short bounded timeout.
    pub(crate) fn connect(addr: SocketAddr) -> Result<Self, String> {
        if !addr.ip().is_loopback() {
            return Err(format!("refusing non-loopback frame-tcp address `{addr}`"));
        }
        let stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2))
            .map_err(|e| format!("failed to connect `--frame-tcp` to {addr}: {e}"))?;
        let _ = stream.set_nodelay(true);
        stream
            .set_nonblocking(true)
            .map_err(|e| format!("failed to configure non-blocking `--frame-tcp`: {e}"))?;
        Ok(Self {
            stream,
            rx_buf: Vec::with_capacity(256),
            latest_npad: None,
            latest_keyboard: None,
        })
    }

    /// Sends a `VRFR` header + RGBA payload (temporarily blocking for reliable full-frame write).
    pub(crate) fn send_frame(
        &mut self,
        hdr: FrameStreamHeader,
        rgba: &[u8],
    ) -> Result<(), io::Error> {
        let expected = usize::try_from(hdr.width)
            .ok()
            .and_then(|w| w.checked_mul(usize::try_from(hdr.height).ok()?))
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "frame size overflow"))?;
        if rgba.len() != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "rgba payload length mismatch",
            ));
        }
        let header_bytes = encode_vrfr_header(hdr);
        let _ = self.stream.set_nonblocking(false);
        let res = self
            .stream
            .write_all(&header_bytes)
            .and_then(|()| self.stream.write_all(rgba));
        let _ = self.stream.set_nonblocking(true);
        res
    }

    fn append_rx_bytes(&mut self, chunk: &[u8]) {
        self.rx_buf.extend_from_slice(chunk);
        let drop_n = self.rx_buf.len().saturating_sub(MAX_INBOUND_RING_BYTES);
        self.rx_buf.drain(..drop_n);
    }

    /// Drains any available `VRIN` / `VRKB` packets without blocking and returns decoded updates.
    pub(crate) fn poll_inputs(&mut self) -> Vec<InboundInputPacket> {
        let mut tmp = [0_u8; 512];
        loop {
            match self.stream.read(&mut tmp) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if let Some(chunk) = tmp.get(..n) {
                        self.append_rx_bytes(chunk);
                    }
                }
            }
        }
        let mut out = Vec::new();
        while self.rx_buf.len() >= 4 {
            let magic = self.rx_buf.get(0..4);
            if magic == Some(b"VRIN".as_slice()) {
                if self.rx_buf.len() < VRIN_PACKET_SIZE {
                    break;
                }
                if let Some(sample) = decode_vrin_packet(&self.rx_buf) {
                    self.latest_npad = Some(sample);
                    out.push(InboundInputPacket::Npad(sample));
                }
                self.rx_buf.drain(..VRIN_PACKET_SIZE);
            } else if magic == Some(b"VRKB".as_slice()) {
                if self.rx_buf.len() < VRKB_PACKET_SIZE {
                    break;
                }
                if let Some(kb) = decode_vrkb_packet(&self.rx_buf) {
                    self.latest_keyboard = Some(kb);
                    out.push(InboundInputPacket::Keyboard(kb));
                }
                self.rx_buf.drain(..VRKB_PACKET_SIZE);
            } else {
                // Re-sync one byte forward on unknown framing bytes.
                self.rx_buf.drain(..1);
            }
        }
        out
    }

    /// Returns the most recent `VRIN` sample received, if any.
    #[must_use]
    pub(crate) const fn latest_npad(&self) -> Option<HidInputSample> {
        self.latest_npad
    }

    /// Returns the most recent `VRKB` keyboard sample received, if any.
    #[must_use]
    pub(crate) const fn latest_keyboard(&self) -> Option<HidKeyboardSample> {
        self.latest_keyboard
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    use super::*;

    #[test]
    fn loopback_validation_and_packet_codecs_roundtrip() {
        assert!(parse_loopback_frame_addr("127.0.0.1:19876").is_ok());
        assert!(parse_loopback_frame_addr("[::1]:19876").is_ok());
        assert!(parse_loopback_frame_addr("192.168.1.10:19876").is_err());
        assert!(parse_loopback_frame_addr("not-an-addr").is_err());

        let hdr = FrameStreamHeader {
            width: 1280,
            height: 720,
            frame_index: 42,
            steps: 99_000,
            draws_3d: 17,
            clears_3d: 3,
        };
        let enc = encode_vrfr_header(hdr);
        assert_eq!(&enc[0..4], b"VRFR");
        assert_eq!(u32::from_le_bytes(enc[4..8].try_into().unwrap()), 1280);
        assert_eq!(u32::from_le_bytes(enc[8..12].try_into().unwrap()), 720);
        assert_eq!(u64::from_le_bytes(enc[12..20].try_into().unwrap()), 42);
        assert_eq!(u64::from_le_bytes(enc[20..28].try_into().unwrap()), 99_000);
        assert_eq!(u32::from_le_bytes(enc[28..32].try_into().unwrap()), 17);
        assert_eq!(u32::from_le_bytes(enc[32..36].try_into().unwrap()), 3);

        assert!(decode_vrin_packet(&[0_u8; 27]).is_none());
        assert!(decode_vrin_packet(&[0_u8; 28]).is_none());
        let mut vrin = [0_u8; VRIN_PACKET_SIZE + 4];
        vrin[0..4].copy_from_slice(b"VRIN");
        vrin[4..12].copy_from_slice(&0x105_u64.to_le_bytes());
        vrin[12..16].copy_from_slice(&(-12_345_i32).to_le_bytes());
        vrin[16..20].copy_from_slice(&23_456_i32.to_le_bytes());
        vrin[20..24].copy_from_slice(&1_000_i32.to_le_bytes());
        vrin[24..28].copy_from_slice(&(-2_000_i32).to_le_bytes());
        let expected_vrin = Some(HidInputSample {
            buttons: 0x105,
            left_x: -12_345,
            left_y: 23_456,
            right_x: 1_000,
            right_y: -2_000,
        });
        assert_eq!(decode_vrin_packet(&vrin[..VRIN_PACKET_SIZE]), expected_vrin);
        assert_eq!(decode_vrin_packet(&vrin), expected_vrin);

        assert!(decode_vrkb_packet(&[0_u8; 43]).is_none());
        assert!(decode_vrkb_packet(&[0_u8; 44]).is_none());
        let mut vrkb = [0_u8; VRKB_PACKET_SIZE + 4];
        vrkb[0..4].copy_from_slice(b"VRKB");
        vrkb[4..12].copy_from_slice(&0x03_u64.to_le_bytes());
        vrkb[12..20].copy_from_slice(&0x10_u64.to_le_bytes());
        vrkb[36..44].copy_from_slice(&0x8000_u64.to_le_bytes());
        let expected_vrkb = Some(HidKeyboardSample {
            modifier: 0x03,
            keys: [0x10, 0, 0, 0x8000],
        });
        assert_eq!(decode_vrkb_packet(&vrkb[..VRKB_PACKET_SIZE]), expected_vrkb);
        assert_eq!(decode_vrkb_packet(&vrkb), expected_vrkb);
        assert!(FrameStreamClient::connect("192.168.1.10:19876".parse().unwrap()).is_err());
    }

    #[test]
    fn frame_stream_client_sends_vrfr_and_receives_vrin_and_vrkb_over_loopback() {
        use std::sync::mpsc;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (step_tx, step_rx) = mpsc::channel::<()>();
        let server = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            sock.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            let mut hdr = [0_u8; VRFR_HEADER_SIZE];
            sock.read_exact(&mut hdr).unwrap();
            let mut px = [0_u8; 16];
            sock.read_exact(&mut px).unwrap();

            let mut vrin = [0_u8; VRIN_PACKET_SIZE];
            vrin[0..4].copy_from_slice(b"VRIN");
            vrin[4..12].copy_from_slice(&1_u64.to_le_bytes());
            let mut vrin2 = [0_u8; VRIN_PACKET_SIZE];
            vrin2[0..4].copy_from_slice(b"VRIN");
            vrin2[4..12].copy_from_slice(&3_u64.to_le_bytes());
            let mut vrkb = [0_u8; VRKB_PACKET_SIZE];
            vrkb[0..4].copy_from_slice(b"VRKB");
            vrkb[4..12].copy_from_slice(&2_u64.to_le_bytes());
            vrkb[12..20].copy_from_slice(&0x20_u64.to_le_bytes());
            let mut vrkb2 = [0_u8; VRKB_PACKET_SIZE];
            vrkb2[0..4].copy_from_slice(b"VRKB");
            vrkb2[4..12].copy_from_slice(&4_u64.to_le_bytes());
            vrkb2[12..20].copy_from_slice(&0x40_u64.to_le_bytes());

            // Phase 1: resync junk + fragmented standalone exact-length VRIN (28 B).
            sock.write_all(&[0xFF_u8; 16]).unwrap();
            sock.write_all(&vrin[..10]).unwrap();
            thread::sleep(Duration::from_millis(10));
            sock.write_all(&vrin[10..]).unwrap();
            step_rx.recv_timeout(Duration::from_secs(2)).unwrap();

            // Phase 2: VRKB followed immediately by VRIN (> 44 B buffered at once).
            let mut combined = Vec::with_capacity(VRKB_PACKET_SIZE + VRIN_PACKET_SIZE);
            combined.extend_from_slice(&vrkb);
            combined.extend_from_slice(&vrin2);
            sock.write_all(&combined).unwrap();
            step_rx.recv_timeout(Duration::from_secs(2)).unwrap();

            // Phase 3: standalone exact-length VRKB (44 B).
            sock.write_all(&vrkb2).unwrap();
            (hdr, px)
        });

        let mut client = FrameStreamClient::connect(addr).unwrap();
        let hdr = FrameStreamHeader {
            width: 2,
            height: 2,
            frame_index: 1,
            steps: 500,
            draws_3d: 2,
            clears_3d: 1,
        };
        assert!(client.send_frame(hdr, &[0_u8; 4]).is_err());
        let rgba = [0xAA_u8; 16];
        client.send_frame(hdr, &rgba).unwrap();

        let poll_until = |c: &mut FrameStreamClient, target: usize| -> Vec<InboundInputPacket> {
            let mut batch = Vec::new();
            for _ in 0..100 {
                batch.extend(c.poll_inputs());
                if batch.len() >= target {
                    break;
                }
                thread::sleep(Duration::from_millis(5));
            }
            batch
        };

        let p1 = poll_until(&mut client, 1);
        assert_eq!(p1.len(), 1);
        assert_eq!(
            client.latest_npad(),
            Some(HidInputSample {
                buttons: 1,
                ..HidInputSample::default()
            })
        );
        step_tx.send(()).unwrap();

        let p2 = poll_until(&mut client, 2);
        assert_eq!(p2.len(), 2);
        assert_eq!(
            client.latest_keyboard(),
            Some(HidKeyboardSample {
                modifier: 2,
                keys: [0x20, 0, 0, 0],
            })
        );
        assert_eq!(
            client.latest_npad(),
            Some(HidInputSample {
                buttons: 3,
                ..HidInputSample::default()
            })
        );
        step_tx.send(()).unwrap();

        let p3 = poll_until(&mut client, 1);
        assert_eq!(p3.len(), 1);
        assert_eq!(
            client.latest_keyboard(),
            Some(HidKeyboardSample {
                modifier: 4,
                keys: [0x40, 0, 0, 0],
            })
        );

        // Deterministic ring-buffer cap boundary check (exact cap keeps prefix; +1 byte evicts).
        client.append_rx_bytes(b"VRIN");
        client.append_rx_bytes(&vec![0xFF_u8; MAX_INBOUND_RING_BYTES - 4]);
        assert_eq!(client.rx_buf.len(), MAX_INBOUND_RING_BYTES);
        assert_eq!(&client.rx_buf[..4], b"VRIN");
        client.append_rx_bytes(&[0xEE_u8]);
        assert_eq!(client.rx_buf.len(), MAX_INBOUND_RING_BYTES);
        assert_eq!(&client.rx_buf[..3], b"RIN");

        let (rx_hdr, rx_px) = server.join().unwrap();
        assert_eq!(rx_hdr, encode_vrfr_header(hdr));
        assert_eq!(rx_px, rgba);
    }
}
