//! Targets that a draw writes on several layers at once.
//!
//! A geometry shader, or a vertex shader on newer guests, can pick the layer of each primitive.
//! Such a draw goes to one image with every layer: a volume for a 3D target, an array otherwise.
//! All other draws reach the first layer only, which is a surface of its own.

use std::borrow::Cow;

use viberden_gpu_core::Maxwell3dZetaTarget;
use viberden_gpu_core::maxwell::MaxwellFrontError;
use viberden_gpu_core::maxwell::{
    BlockLinearRuns, BlockLinearSubrect, BlockLinearSurfaceDesc, GpuExecError, GpuMemoryBus,
    Maxwell3dRenderTarget, Maxwell3dSurfaceLayout, unswizzle_subrect_with_gob_swap,
};
use viberden_shader::{AttrId, AttributeWords, TranslateResult};
use viberden_types::{ByteLen, GpuVAddr};

use super::ranges::PhysRangeCache;
use super::surface_io::{
    UnpackedZetaDs, pack_dirty_storage_image_layers, pack_dirty_surface_for_guest,
    read_rt_pixels_from_bus_gob_swap, read_zeta_raw_with_swizzled_gob_swap,
    rt_pixel_width_and_format, unpack_zeta_depth_stencil,
};
use super::texture_cache::DrawScratchBuffers;
use super::tic::check_surface_limit;
use super::worker::OptionalDrawStages;
use crate::maxwell_3d::DirtySurfaceReadback;
use crate::resident_surfaces::{ResidentSurfacePackingMeta, join_phys_ranges};

/// Guest memory of each layer of a target, in order.
type LayerRanges = Vec<Vec<(u64, u64)>>;

/// Bytes of each layer in guest layout, and the memory of each.
type PackedLayers<'a> = (Vec<Vec<u8>>, &'a [Vec<(u64, u64)>]);

/// The layers of its targets that a draw reaches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DrawnLayers {
    First,
    /// The last shader before the rasterizer picks the layer.
    Any,
}

impl DrawnLayers {
    pub(super) fn of(vertex: &TranslateResult, optional: Option<&OptionalDrawStages>) -> Self {
        let layer = AttributeWords::of(&[AttrId::Layer]);
        let (last, passed_on) = match optional {
            Some(stages) => {
                let last = stages.gs.as_ref().or(stages.tes.as_ref());
                (last.map_or(vertex, |(_, tr, _)| tr), stages.passthrough)
            }
            None => (vertex, AttributeWords::default()),
        };
        if last.resources.output_attrs.contains(&AttrId::Layer)
            || passed_on.without(layer) != passed_on
        {
            Self::Any
        } else {
            Self::First
        }
    }

    fn count(self, depth: u16, is_volume: bool, layer_stride: u32) -> u32 {
        if self == Self::First || !(is_volume || layer_stride > 0) {
            1
        } else {
            u32::from(depth.max(1))
        }
    }

    /// Layers of `rt` that go to one image.
    pub(super) fn in_rt(self, rt: &Maxwell3dRenderTarget) -> u32 {
        match rt.layout {
            Maxwell3dSurfaceLayout::Linear => 1,
            Maxwell3dSurfaceLayout::BlockLinear { .. } => {
                self.count(rt.depth, rt.is_volume, rt.layer_stride)
            }
        }
    }

    /// Layers of `zeta` that go to one image.
    pub(super) fn in_zeta(self, zeta: &Maxwell3dZetaTarget) -> Result<u32, GpuExecError> {
        let layers = match zeta.layout {
            Maxwell3dSurfaceLayout::Linear => 1,
            Maxwell3dSurfaceLayout::BlockLinear { .. } => {
                self.count(zeta.depth, zeta.is_volume, zeta.layer_stride)
            }
        };
        // The host has no depth image that is a volume.
        if zeta.is_volume && layers > 1 {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_layered_volume_zeta",
            });
        }
        Ok(layers)
    }
}

fn layer_address(first: GpuVAddr, stride: u32, layer: u32) -> Result<GpuVAddr, GpuExecError> {
    u64::from(stride)
        .checked_mul(u64::from(layer))
        .and_then(|offset| first.checked_add(ByteLen::new(offset)))
        .ok_or(GpuExecError::Front(MaxwellFrontError::InvalidEngineConfig(
            "target layer address overflow",
        )))
}

/// One layer of an array target as a target of its own.
pub(super) fn rt_layer(
    rt: &Maxwell3dRenderTarget,
    layer: u32,
) -> Result<Maxwell3dRenderTarget, GpuExecError> {
    Ok(Maxwell3dRenderTarget {
        address: layer_address(rt.address, rt.layer_stride, layer)?,
        depth: 1,
        ..*rt
    })
}

pub(super) fn zeta_layer(
    zeta: &Maxwell3dZetaTarget,
    layer: u32,
) -> Result<Maxwell3dZetaTarget, GpuExecError> {
    Ok(Maxwell3dZetaTarget {
        address: layer_address(zeta.address, zeta.layer_stride, layer)?,
        depth: 1,
        ..*zeta
    })
}

/// Guest memory of the layers of an array target, each made of `runs`: layer by layer, and
/// together.
pub(super) fn array_ranges(
    first: GpuVAddr,
    stride: u32,
    layers: u32,
    runs: BlockLinearRuns,
    cache: &mut PhysRangeCache,
    bus: &dyn GpuMemoryBus,
) -> Result<(LayerRanges, Vec<(u64, u64)>), GpuExecError> {
    let mut by_layer = LayerRanges::new();
    let mut all = Vec::new();
    for layer in 0..layers {
        let ranges = cache.resolve_runs(layer_address(first, stride, layer)?, runs, bus)?;
        all.extend_from_slice(&ranges);
        by_layer.push(ranges.to_vec());
    }
    join_phys_ranges(&mut all);
    Ok((by_layer, all))
}

/// Pixels of the first `layers` layers of `rt`, one layer after the other.
pub(super) fn read_rt_layers(
    rt: &Maxwell3dRenderTarget,
    layers: u32,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    if layers <= 1 {
        return read_rt_pixels_from_bus_gob_swap(rt, turing_gob_swap, bus);
    }
    if rt.is_volume {
        return read_rt_volume(rt, turing_gob_swap, bus);
    }
    let mut pixels = Vec::new();
    for layer in 0..layers {
        let one = rt_layer(rt, layer)?;
        pixels.extend(read_rt_pixels_from_bus_gob_swap(
            &one,
            turing_gob_swap,
            bus,
        )?);
    }
    Ok(pixels)
}

fn read_rt_volume(
    rt: &Maxwell3dRenderTarget,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    const TOO_LARGE: GpuExecError = GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow");
    let Maxwell3dSurfaceLayout::BlockLinear {
        block_height_log2,
        block_depth_log2,
    } = rt.layout
    else {
        return Err(GpuExecError::InvalidSurface("maxwell3d_linear_volume"));
    };
    let (width, format) = rt_pixel_width_and_format(rt)?;
    let row_bytes = width
        .checked_mul(format.bytes_per_pixel())
        .ok_or(TOO_LARGE)?;
    let depth = u32::from(rt.depth.max(1));
    let runs = BlockLinearRuns::new(
        row_bytes,
        rt.height,
        depth,
        block_height_log2,
        block_depth_log2,
    )?;
    let tiled_len = usize::try_from(runs.extent().get()).map_err(|_| TOO_LARGE)?;
    check_surface_limit(tiled_len)?;
    let mut tiled = vec![0u8; tiled_len];
    bus.read_gpu(rt.address, &mut tiled)?;
    let slice_len = usize::try_from(u64::from(row_bytes).saturating_mul(u64::from(rt.height)))
        .map_err(|_| TOO_LARGE)?;
    let slices = usize::try_from(depth).map_err(|_| TOO_LARGE)?;
    let mut pixels = vec![0u8; slice_len.checked_mul(slices).ok_or(TOO_LARGE)?];
    for (origin_z, slice) in (0u32..).zip(pixels.chunks_exact_mut(slice_len.max(1))) {
        let rect = BlockLinearSubrect {
            surface: BlockLinearSurfaceDesc {
                width_bytes: row_bytes,
                height: rt.height,
                depth,
                block_height_log2,
                block_depth_log2,
            },
            origin_x_bytes: 0,
            origin_y: 0,
            origin_z,
            extent_x_bytes: row_bytes,
            num_lines: rt.height,
            pitch_linear: row_bytes,
            reverse_linear_rows: false,
        };
        unswizzle_subrect_with_gob_swap(slice, &tiled, rect, turing_gob_swap)?;
    }
    Ok(pixels)
}

/// Depth and stencil of the first `layers` layers of `zeta`, one layer after the other.
pub(super) fn read_zeta_layers(
    zeta: &Maxwell3dZetaTarget,
    layers: u32,
    turing_gob_swap: bool,
    scratch: &mut DrawScratchBuffers,
    bus: &mut dyn GpuMemoryBus,
) -> Result<UnpackedZetaDs, GpuExecError> {
    let (mut depth, mut stencil) = (None::<Vec<u8>>, None::<Vec<u8>>);
    for layer in 0..layers.max(1) {
        let one = zeta_layer(zeta, layer)?;
        let (format, raw, _) =
            read_zeta_raw_with_swizzled_gob_swap(&one, bus, Some(scratch), turing_gob_swap)?;
        let (d, s) = unpack_zeta_depth_stencil(format, &raw, true, format.has_stencil())?;
        scratch.return_zeta_linear(raw);
        if layers <= 1 {
            return Ok((d, s));
        }
        for (all, layer) in [(&mut depth, d), (&mut stencil, s)] {
            if let Some(bytes) = layer {
                all.get_or_insert_default().extend(bytes);
            }
        }
    }
    Ok((depth, stencil))
}

/// The bytes of one layer and the runs of physical memory where they go.
type LayerBytes<'a> = (Cow<'a, [u8]>, Cow<'a, [(u64, u64)]>);

/// A surface as guest memory has it.
pub(super) struct PackedSurface<'a> {
    layers: Vec<LayerBytes<'a>>,
    owned_rows: Option<std::sync::Arc<[(u64, u64)]>>,
}

impl<'a> PackedSurface<'a> {
    pub(super) fn new(
        readback: &'a DirtySurfaceReadback,
        turing_gob_swap: bool,
    ) -> Result<Self, GpuExecError> {
        let layers = match pack_layers(readback, turing_gob_swap)? {
            Some((layers, places)) => layers
                .into_iter()
                .map(Cow::Owned)
                .zip(places.iter().map(|runs| Cow::Borrowed(runs.as_slice())))
                .collect(),
            // The bytes are those of the whole place of the surface; the ones after its rows stay
            // as guest memory has them.
            None => vec![(
                pack_dirty_surface_for_guest(readback, turing_gob_swap)?,
                Cow::Owned(readback.key.rows().to_vec()),
            )],
        };
        Ok(Self {
            layers,
            owned_rows: readback.owned_rows.clone(),
        })
    }

    /// The bytes for each run of physical memory (clipped to `owned_rows` for partial surfaces).
    pub(super) fn writes(&self) -> Vec<(u64, &[u8])> {
        let mut writes = Vec::new();
        for (bytes, runs) in &self.layers {
            let mut left: &[u8] = bytes.as_ref();
            for &(start, len) in runs.iter() {
                let len = usize::try_from(len).unwrap_or(usize::MAX).min(left.len());
                let (run, rest) = left.split_at_checked(len).unwrap_or((left, &[]));
                if run.is_empty() {
                    break;
                }
                match &self.owned_rows {
                    None => writes.push((start, run)),
                    Some(owned) => {
                        let run_end =
                            start.saturating_add(u64::try_from(run.len()).unwrap_or(u64::MAX));
                        for &(o_start, o_len) in owned.iter() {
                            let o_end = o_start.saturating_add(o_len);
                            if o_end <= start {
                                continue;
                            }
                            if o_start >= run_end {
                                break;
                            }
                            let ov_s = start.max(o_start);
                            let ov_e = run_end.min(o_end);
                            let lo = usize::try_from(ov_s.saturating_sub(start)).unwrap_or(0);
                            let hi =
                                usize::try_from(ov_e.saturating_sub(start)).unwrap_or(run.len());
                            if let Some(sub) = run.get(lo..hi)
                                && !sub.is_empty()
                            {
                                writes.push((ov_s, sub));
                            }
                        }
                    }
                }
                left = rest;
            }
        }
        writes
    }
}

/// Bytes of each layer of a surface that went back to guest memory, and where they go.
fn pack_layers(
    readback: &DirtySurfaceReadback,
    turing_gob_swap: bool,
) -> Result<Option<PackedLayers<'_>>, GpuExecError> {
    const MISMATCH: GpuExecError = GpuExecError::InvalidSurface("zeta_layer_readback_mismatch");
    match &readback.packing_meta {
        ResidentSurfacePackingMeta::Layers {
            layer_phys_ranges, ..
        } => Ok(Some((
            pack_dirty_storage_image_layers(readback, turing_gob_swap)?,
            layer_phys_ranges,
        ))),
        ResidentSurfacePackingMeta::DepthStencil {
            zeta,
            layer_phys_ranges,
        } if !layer_phys_ranges.is_empty() => {
            let layers = layer_phys_ranges.len();
            let part = |bytes: &[u8], layer: usize| -> Result<Vec<u8>, GpuExecError> {
                let len = bytes.len().checked_div(layers).unwrap_or(0);
                let start = len.saturating_mul(layer);
                bytes
                    .get(start..start.saturating_add(len))
                    .map(<[u8]>::to_vec)
                    .ok_or(MISMATCH)
            };
            let mut packed = Vec::with_capacity(layers);
            for layer in 0..layers {
                let one = DirtySurfaceReadback {
                    key: readback.key.clone(),
                    owned_rows: None,
                    image_id: readback.image_id,
                    producer_gen: readback.producer_gen,
                    packing_meta: ResidentSurfacePackingMeta::DepthStencil {
                        zeta: *zeta,
                        layer_phys_ranges: Vec::new(),
                    },
                    color_or_depth_bytes: part(&readback.color_or_depth_bytes, layer)?,
                    stencil_bytes: match &readback.stencil_bytes {
                        Some(bytes) => Some(part(bytes, layer)?),
                        None => None,
                    },
                    origin: readback.origin,
                };
                packed.push(pack_dirty_surface_for_guest(&one, turing_gob_swap)?.into_owned());
            }
            Ok(Some((packed, layer_phys_ranges)))
        }
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn packed_surface_writes_clips_to_owned_rows() {
        let bytes: Cow<'_, [u8]> = Cow::Owned((0u8..16).collect::<Vec<u8>>());
        let runs: &[(u64, u64)] = &[(100, 10), (200, 6)];

        let whole = PackedSurface {
            layers: vec![(bytes.clone(), Cow::Borrowed(runs))],
            owned_rows: None,
        };
        assert_eq!(
            whole.writes(),
            vec![(100, &bytes[0..10]), (200, &bytes[10..16])]
        );

        let partial = PackedSurface {
            layers: vec![(bytes.clone(), Cow::Borrowed(runs))],
            owned_rows: Some(Arc::from([
                (50, 10),  // disjoint before [100..110)
                (90, 10),  // touching before (o_end == 100)
                (98, 4),   // left overlap -> [100..102)
                (104, 0),  // zero-length inside run -> skipped
                (105, 3),  // middle overlap -> [105..108)
                (110, 5),  // touching after (o_start == 110)
                (198, 5),  // left overlap on second run -> [200..203)
                (205, 10), // right overlap on second run -> [205..206)
                (300, 10), // disjoint after
            ])),
        };
        assert_eq!(
            partial.writes(),
            vec![
                (100, &bytes[0..2]),
                (105, &bytes[5..8]),
                (200, &bytes[10..13]),
                (205, &bytes[15..16]),
            ]
        );
    }
}
