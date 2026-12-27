//! Why images and buffers written on the GPU went through guest memory.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use ash::vk;
use viberden_hw_spec::maxwell::{TicDescriptor, TicHeaderVersion};

use super::surface_mirror::Surfaces;
use crate::resident_surfaces::{ResidentSurfaceKey, ResidentSurfaceLayout, SurfaceOrigin};

/// Kinds of landing told apart; the ones past it count together.
const MAX_KINDS: usize = 256;
/// Surfaces named in one kind.
const MAX_SURFACES: usize = 3;

/// Counts the landings by what asked for the memory and the surfaces that were there. Each of them
/// costs a wait for the GPU and a copy, and often the way back.
#[derive(Debug, Default)]
pub(crate) struct ImageLandings(Mutex<BTreeMap<String, u64>>);

impl ImageLandings {
    /// A texture that no resident surface could stand for, not even in parts or converted, because
    /// of `why`.
    pub(super) fn record_texture(
        &self,
        tic: &TicDescriptor,
        surfaces: Surfaces<'_, '_>,
        phys_ranges: &[(u64, u64)],
        why: &'static str,
    ) {
        let mut kind = format!("texture ({why}) ");
        describe_texture(&mut kind, tic);
        self.record(kind, drawn_on(surfaces, phys_ranges), phys_ranges);
    }

    /// A surface that the GPU draws on where another one is, which could not hand its bytes over
    /// because of `why`.
    pub(super) fn record_target(
        &self,
        target: &ResidentSurfaceKey,
        surfaces: Surfaces<'_, '_>,
        why: &'static str,
    ) {
        let mut kind = format!("target ({why}) ");
        describe_surface(&mut kind, target, None, SurfaceOrigin::Unknown);
        self.record(
            kind,
            drawn_on(surfaces, &target.phys_ranges).filter(|(key, _, _)| *key != target),
            &target.phys_ranges,
        );
    }

    /// `by` reads or writes the memory of a surface by its address.
    pub(super) fn record_access<'a>(
        &self,
        by: &'static str,
        surfaces: impl IntoIterator<Item = (&'a ResidentSurfaceKey, SurfaceOrigin)>,
        phys_ranges: &[(u64, u64)],
    ) {
        let len = phys_ranges
            .iter()
            .fold(0_u64, |sum, &(_, len)| sum.saturating_add(len));
        self.record(
            format!("{by} of 0x{len:x}"),
            surfaces
                .into_iter()
                .map(|(key, origin)| (key, None, origin)),
            phys_ranges,
        );
    }

    fn record<'a>(
        &self,
        mut kind: String,
        surfaces: impl Iterator<Item = (&'a ResidentSurfaceKey, Option<vk::Format>, SurfaceOrigin)>,
        phys_ranges: &[(u64, u64)],
    ) {
        for (index, (key, format, origin)) in surfaces.enumerate() {
            if index == MAX_SURFACES {
                kind.push_str(" ...");
                break;
            }
            kind.push_str(" <- ");
            describe_surface(&mut kind, key, format, origin);
            let start = |ranges: &[(u64, u64)]| ranges.first().map_or(0, |&(start, _)| start);
            let (asked, surface) = (start(phys_ranges), start(&key.phys_ranges));
            let _ = if surface >= asked {
                write!(kind, " at=+0x{:x}", surface.saturating_sub(asked))
            } else {
                write!(kind, " at=-0x{:x}", asked.saturating_sub(surface))
            };
        }
        let mut kinds = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let kind = if kinds.len() < MAX_KINDS || kinds.contains_key(&kind) {
            kind
        } else {
            String::from("others")
        };
        let count = kinds.entry(kind).or_default();
        *count = count.saturating_add(1);
    }

    /// The most frequent kinds and how often each happened.
    pub(crate) fn most_frequent(&self, count: usize) -> Vec<(String, u64)> {
        let kinds = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let mut kinds: Vec<_> = kinds.iter().map(|(kind, &n)| (kind.clone(), n)).collect();
        kinds.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        kinds.truncate(count);
        kinds
    }
}

/// Counts the waits for buffers that programs wrote by who read them, how much of them and how much
/// the programs may have written. Each is a wait for the GPU.
#[derive(Debug, Default)]
pub(crate) struct BufferLandings(Mutex<BTreeMap<BufferLanding, (u64, Duration)>>);

/// Who read, how many bytes, and what was written.
type BufferLanding = (&'static str, u64, WrittenBytes);

/// What the GPU may have written to the buffers of a landing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct WrittenBytes {
    pub(super) bytes: u64,
    /// Whether some of them are reports of a counter.
    pub(super) reports: bool,
}

impl BufferLandings {
    pub(super) fn record(
        &self,
        by: &'static str,
        phys_ranges: &[(u64, u64)],
        written: WrittenBytes,
        time: Duration,
    ) {
        let lens = phys_ranges.iter().map(|&(_, len)| len);
        let kind = (by, lens.fold(0, u64::saturating_add), written);
        let mut kinds = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let kind = if kinds.len() < MAX_KINDS || kinds.contains_key(&kind) {
            kind
        } else {
            (by, 0, WrittenBytes::default())
        };
        let (count, sum) = kinds.entry(kind).or_default();
        *count = count.saturating_add(1);
        *sum = sum.saturating_add(time);
    }

    /// The kinds that took longest, how often each happened and the time of all of them.
    pub(crate) fn longest(&self, count: usize) -> Vec<(String, u64, Duration)> {
        let kinds = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let mut kinds: Vec<_> = kinds.iter().map(|(&kind, &sum)| (kind, sum)).collect();
        kinds.sort_by_key(|&(_, (_, time))| std::cmp::Reverse(time));
        kinds.truncate(count);
        let named = kinds.into_iter().map(|((by, read, written), (n, time))| {
            let WrittenBytes { bytes, reports } = written;
            let what = if reports { " reports" } else { "" };
            let kind = if (read, bytes) == (0, 0) {
                format!("{by} others")
            } else {
                format!("{by} of 0x{read:x} written=0x{bytes:x}{what}")
            };
            (kind, n, time)
        });
        named.collect()
    }
}

fn drawn_on<'a>(
    surfaces: Surfaces<'a, '_>,
    phys_ranges: &[(u64, u64)],
) -> impl Iterator<Item = (&'a ResidentSurfaceKey, Option<vk::Format>, SurfaceOrigin)> + use<'a> {
    surfaces
        .drawn_on(phys_ranges)
        .map(|s| (&s.key, Some(s.base_format), SurfaceOrigin::Unknown))
}

fn describe_texture(text: &mut String, tic: &TicDescriptor) {
    let _ = write!(
        text,
        "{:?} {}x{}x{} {:?} srgb={} mips={}..={}/{}",
        tic.texture_type,
        tic.width,
        tic.height,
        tic.depth,
        tic.format,
        tic.srgb,
        tic.res_min_mip_level,
        tic.res_max_mip_level,
        tic.max_mip_level,
    );
    let _ = match tic.header_version {
        TicHeaderVersion::Pitch => write!(text, " pitch={}", tic.pitch_bytes),
        _ => write!(text, " block={:?}", tic.block_size_log2),
    };
}

fn describe_surface(
    text: &mut String,
    key: &ResidentSurfaceKey,
    format: Option<vk::Format>,
    origin: SurfaceOrigin,
) {
    let _ = write!(
        text,
        "{}x{}x{} layers={} texel={}",
        key.width, key.height, key.depth, key.array_layers, key.bpp_bytes
    );
    let _ = match format {
        Some(format) => write!(text, " {format:?}"),
        None if key.is_depth_stencil => write!(text, " depth"),
        None => Ok(()),
    };
    let _ = match key.layout {
        ResidentSurfaceLayout::Linear { pitch_bytes } => write!(text, " pitch={pitch_bytes}"),
        ResidentSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => write!(text, " block=[{block_height_log2}, {block_depth_log2}]"),
    };
    if origin != SurfaceOrigin::Unknown {
        let _ = write!(text, " src={}", origin.as_str());
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::maxwell_3d_state::Maxwell3dSampleCount;

    fn surface(start: u64, width: u32) -> ResidentSurfaceKey {
        ResidentSurfaceKey {
            phys_ranges: Arc::from([(start, 0x100)]),
            width,
            height: 1,
            depth: 1,
            is_3d: false,
            array_layers: 1,
            bpp_bytes: 4,
            layout: ResidentSurfaceLayout::Linear { pitch_bytes: 256 },
            sample_count: Maxwell3dSampleCount::S1,
            is_depth_stencil: false,
            canonical_format: vk::Format::R8G8B8A8_UNORM,
            zeta_guest_format: None,
        }
    }

    #[test]
    fn the_most_frequent_landings_come_first_with_what_was_there() {
        let landings = ImageLandings::default();
        landings.record_access(
            "cpu access",
            [(&surface(0x1000, 7), SurfaceOrigin::Unknown)],
            &[(0x1040, 4)],
        );
        for _ in 0..2 {
            landings.record_access(
                "cpu access",
                [(&surface(0x1000, 9), SurfaceOrigin::Unknown)],
                &[(0xF00, 0x200)],
            );
        }
        let surface = |width| format!("{width}x1x1 layers=1 texel=4 pitch=256");
        assert_eq!(
            landings.most_frequent(5),
            [
                (
                    format!("cpu access of 0x200 <- {} at=+0x100", surface(9)),
                    2
                ),
                (format!("cpu access of 0x4 <- {} at=-0x40", surface(7)), 1),
            ]
        );
        assert_eq!(landings.most_frequent(1).len(), 1);
    }

    #[test]
    fn the_waits_for_buffers_that_took_longest_come_first() {
        let landings = BufferLandings::default();
        let ms = Duration::from_millis;
        let written = |bytes, reports| WrittenBytes { bytes, reports };
        landings.record("guest", &[(0x1000, 0x1000)], written(0x40, false), ms(2));
        landings.record("guest", &[(0x5000, 0x1000)], written(0x40, false), ms(3));
        landings.record("guest", &[(0x5000, 0x1000)], written(0x40, true), ms(4));
        landings.record(
            "macro",
            &[(0x10, 4), (0x20, 4)],
            written(0x80, false),
            ms(9),
        );
        assert_eq!(
            landings.longest(5),
            [
                (String::from("macro of 0x8 written=0x80"), 1, ms(9)),
                (String::from("guest of 0x1000 written=0x40"), 2, ms(5)),
                (
                    String::from("guest of 0x1000 written=0x40 reports"),
                    1,
                    ms(4)
                ),
            ]
        );
        for bytes in 0..300 {
            landings.record("guest", &[(0, 4)], written(bytes, false), ms(1));
        }
        assert_eq!(landings.longest(1)[0].0, "guest others");
    }

    #[test]
    fn a_session_with_too_many_kinds_counts_the_rest_together() {
        let landings = ImageLandings::default();
        for width in 0..300 {
            landings.record_access(
                "cpu access",
                [(&surface(0, width), SurfaceOrigin::Unknown)],
                &[(0, 4)],
            );
        }
        let kinds = landings.most_frequent(usize::MAX);
        assert_eq!(kinds.len(), MAX_KINDS + 1);
        assert_eq!(kinds[0], (String::from("others"), 300 - MAX_KINDS as u64));
    }
}
