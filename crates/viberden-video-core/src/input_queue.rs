//! Bounded queue of submitted bitstream packets (`INativeVideoCodec::Submit`, cmd `109`).
//!
//! Semantics from Vibeden `native_video_input_queue.h` (itself from `zortos293/lichii` nx2
//! `cc549b0`): past [`REFUSE_AT`] packets or the transfer memory size, a non-EOS packet is
//! refused (busy) and held. A client that retries the same packet gets the held one dropped; a
//! client that ignores busy and submits the next packet gets the held one queued ahead of it, so
//! inter-frame codecs never lose a reference frame.

use std::collections::VecDeque;

/// Queued packets at which non-EOS submissions are refused.
pub const REFUSE_AT: usize = 24;

/// One submitted packet.
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub struct PendingInput {
    /// Bitstream bytes (empty for a bare end of stream).
    pub bytes: Vec<u8>,
    /// Session-unique, increasing submission id.
    pub submission_id: u64,
    /// Client timestamp (microseconds).
    pub timestamp: u64,
    /// End of stream after this packet.
    pub eos: bool,
}

/// Result of [`InputQueue::submit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubmitOutcome {
    /// Id given to the packet, `None` when it was refused and held.
    pub accepted: Option<u64>,
    /// A previously refused packet was queued ahead of this one.
    pub promoted_held: bool,
}

/// The bounded input queue.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct InputQueue {
    inputs: VecDeque<PendingInput>,
    pending_bytes: u64,
    held: Option<PendingInput>,
    next_id: u64,
    preserved_refused: u64,
}

impl InputQueue {
    /// Queues a packet, refusing (and holding) it past the limits unless it ends the stream.
    pub fn submit(
        &mut self,
        bytes: Vec<u8>,
        timestamp: u64,
        eos: bool,
        max_bytes: u64,
    ) -> SubmitOutcome {
        let mut promoted_held = false;
        if let Some(mut held) = self.held.take()
            && (held.timestamp != timestamp || held.eos != eos || held.bytes != bytes)
        {
            held.submission_id = self.take_id();
            self.push(held);
            self.preserved_refused = self.preserved_refused.saturating_add(1);
            promoted_held = true;
        }
        let len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        if !eos
            && (self.inputs.len() >= REFUSE_AT
                || self.pending_bytes.saturating_add(len) > max_bytes)
        {
            self.held = Some(PendingInput {
                bytes,
                submission_id: 0,
                timestamp,
                eos,
            });
            return SubmitOutcome {
                accepted: None,
                promoted_held,
            };
        }
        let id = self.take_id();
        self.push(PendingInput {
            bytes,
            submission_id: id,
            timestamp,
            eos,
        });
        SubmitOutcome {
            accepted: Some(id),
            promoted_held,
        }
    }

    fn take_id(&mut self) -> u64 {
        self.next_id = self.next_id.saturating_add(1);
        self.next_id
    }

    fn push(&mut self, input: PendingInput) {
        let len = u64::try_from(input.bytes.len()).unwrap_or(u64::MAX);
        self.pending_bytes = self.pending_bytes.saturating_add(len);
        self.inputs.push_back(input);
    }

    /// Takes the oldest packet.
    pub fn pop(&mut self) -> Option<PendingInput> {
        let input = self.inputs.pop_front()?;
        let len = u64::try_from(input.bytes.len()).unwrap_or(u64::MAX);
        self.pending_bytes = self.pending_bytes.saturating_sub(len);
        Some(input)
    }

    /// Drops every queued and held packet (ids keep increasing).
    pub fn clear(&mut self) {
        self.inputs.clear();
        self.pending_bytes = 0;
        self.held = None;
    }

    /// No packet is queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inputs.is_empty()
    }

    /// Queued packets.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inputs.len()
    }

    /// Whether a non-EOS packet would be accepted now (the submission event's state).
    #[must_use]
    pub fn has_room(&self, max_bytes: u64) -> bool {
        self.inputs.len() < REFUSE_AT && self.pending_bytes < max_bytes
    }

    /// Refused packets queued later because the client moved on (diagnostic).
    #[must_use]
    pub const fn preserved_refused(&self) -> u64 {
        self.preserved_refused
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(queue: &mut InputQueue, n: u64) {
        for i in 0..n {
            assert!(queue.submit(vec![1], i, false, 1 << 20).accepted.is_some());
        }
    }

    #[test]
    fn a_full_queue_holds_a_refused_packet_and_drops_its_retry() {
        let mut queue = InputQueue::default();
        fill(&mut queue, 24);
        assert!(!queue.has_room(1 << 20));
        let refused = queue.submit(vec![9], 100, false, 1 << 20);
        assert_eq!(
            refused,
            SubmitOutcome {
                accepted: None,
                promoted_held: false
            }
        );
        assert_eq!(queue.pop().map(|p| p.submission_id), Some(1));
        // The retry of the same packet replaces the held copy: no duplicate.
        let retry = queue.submit(vec![9], 100, false, 1 << 20);
        assert_eq!(
            retry,
            SubmitOutcome {
                accepted: Some(25),
                promoted_held: false
            }
        );
        assert_eq!(queue.len(), 24);
        assert_eq!(queue.preserved_refused(), 0);
    }

    #[test]
    fn moving_on_queues_the_held_packet_first() {
        let mut queue = InputQueue::default();
        fill(&mut queue, 24);
        assert_eq!(queue.submit(vec![9], 100, false, 1 << 20).accepted, None);
        for _ in 0..24 {
            queue.pop();
        }
        let next = queue.submit(vec![10], 101, false, 1 << 20);
        assert_eq!(
            next,
            SubmitOutcome {
                accepted: Some(26),
                promoted_held: true
            }
        );
        let order: Vec<_> = std::iter::from_fn(|| queue.pop())
            .map(|p| (p.timestamp, p.submission_id))
            .collect();
        assert_eq!(order, [(100, 25), (101, 26)]);
        assert_eq!(queue.preserved_refused(), 1);
        // A held packet differing only in its EOS flag or bytes also counts as moved on.
        fill(&mut queue, 24);
        assert_eq!(queue.submit(vec![9], 7, false, 1 << 20).accepted, None);
        assert!(queue.submit(Vec::new(), 7, true, 1 << 20).promoted_held);
        queue.clear();
        fill(&mut queue, 24);
        assert_eq!(queue.submit(vec![9], 7, false, 1 << 20).accepted, None);
        assert!(queue.submit(vec![8], 7, false, 1 << 20).promoted_held);
        // Only the timestamp, or only the EOS flag, differing also counts.
        queue.clear();
        fill(&mut queue, 24);
        assert_eq!(queue.submit(vec![9], 7, false, 1 << 20).accepted, None);
        assert!(queue.submit(vec![9], 8, false, 1 << 20).promoted_held);
        queue.clear();
        fill(&mut queue, 24);
        assert_eq!(queue.submit(vec![9], 7, false, 1 << 20).accepted, None);
        assert!(queue.submit(vec![9], 7, true, 1 << 20).promoted_held);
    }

    #[test]
    fn byte_budget_and_eos_bypass() {
        let mut queue = InputQueue::default();
        assert!(queue.has_room(10));
        assert!(queue.submit(vec![0; 6], 0, false, 10).accepted.is_some());
        assert!(queue.has_room(10));
        assert!(queue.submit(vec![0; 4], 1, false, 10).accepted.is_some());
        assert!(!queue.has_room(10));
        assert!(queue.submit(vec![0; 1], 2, false, 10).accepted.is_none());
        // End of stream is always accepted.
        assert!(queue.submit(vec![0; 1], 2, true, 10).accepted.is_some());
        assert_eq!(queue.pop().map(|p| p.bytes.len()), Some(6));
        assert!(!queue.is_empty());
        queue.clear();
        assert!(queue.is_empty());
        assert!(queue.has_room(1));
    }
}
