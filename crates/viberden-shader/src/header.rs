//! Maxwell 80-byte Shader Program Header (SPH) parser (`docs/architecture.md` §8.3).
//!
//! Layout verified against NVIDIA Open GPU Doc (`Shader-Program-Header.html`) and
//! `Vibeden/src/shader_recompiler/program_header.h`.

use crate::contract::{GeometryOutputTopology, ShaderError, ShaderStage};

/// Exact byte length of a Maxwell Shader Program Header (SPH).
pub const MAXWELL_HEADER_BYTES: usize = 80;

/// SPH layout discriminant (`common0[4:0]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaxwellSphType {
    /// Vertex, Tessellation, or Geometry shader header (`sph_type = 1`).
    Vtg = 1,
    /// Pixel (Fragment) shader header (`sph_type = 2`).
    Ps = 2,
}

/// Per-component pixel shader interpolation mode (`ps.imap_generic_vector`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelImap {
    Unused = 0,
    Constant = 1,
    Perspective = 2,
    ScreenLinear = 3,
}

impl PixelImap {
    #[must_use]
    const fn from_bits(bits: u8) -> Self {
        match bits & 0x3 {
            1 => Self::Constant,
            2 => Self::Perspective,
            3 => Self::ScreenLinear,
            _ => Self::Unused,
        }
    }
}

/// Parsed Maxwell 80-byte Shader Program Header.
#[expect(
    clippy::struct_excessive_bools,
    reason = "fields mirror independent 1-bit hardware flags in the Maxwell 80-byte SPH"
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaxwellHeader {
    pub sph_type: MaxwellSphType,
    pub version: u8,
    pub stage: ShaderStage,
    pub mrt_enable: bool,
    pub kills_pixels: bool,
    pub does_global_store: bool,
    pub sass_version: u8,
    /// `common0[26]`: shader executes global/local/shared load or store instructions (`Vibeden program_header.h:42`).
    pub does_load_or_store: bool,
    /// `common0[27]`: shader executes FP64 instructions (`Vibeden program_header.h:43`).
    pub does_fp64: bool,
    pub local_memory_size: u64,
    pub local_memory_crs_size: u32,
    /// `common2[31:24]`: Geometry shader invocations per input primitive (`0` or `1` -> 1 invocation).
    pub gs_threads_per_input_primitive: u8,
    /// `common3[27:24]`: raw Geometry shader output topology (`1=PointList, 6=LineStrip, 7=TriangleStrip`).
    pub gs_output_topology_raw: u8,
    /// `common4[11:0]`: Geometry shader maximum emitted vertices per invocation.
    pub gs_max_output_vertices: u16,
    /// VTG input position mask (`[7:4]` of `imap_systemb`) or PS position mask.
    pub imap_position_mask: u8,
    /// VTG output position mask (`[7:4]` of `omap_systemb`); 0 for PS.
    pub omap_position_mask: u8,
    /// Per-generic-attribute 4-bit component mask for VTG inputs (0..32).
    pub vtg_imap_generic: [u8; 32],
    /// Per-generic-attribute 4-bit component mask for VTG outputs (0..32).
    pub vtg_omap_generic: [u8; 32],
    /// Per-generic-attribute raw 8-bit `PixelImap` entries for PS inputs (0..32).
    pub ps_imap_generic: [u8; 32],
    /// PS color target output mask: 8 render targets × 4-bit RGBA component mask.
    pub ps_omap_target: u32,
    pub ps_omap_sample_mask: bool,
    pub ps_omap_depth: bool,
    /// Raw 80-byte header retained for deterministic [`crate::ShaderCacheKey`] hashing.
    pub raw: [u8; MAXWELL_HEADER_BYTES],
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn unpack_generic_nibbles(packed: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (pair_idx, &byte) in packed.iter().enumerate() {
        let base = pair_idx.saturating_mul(2);
        if let Some(lo) = out.get_mut(base) {
            *lo = byte & 0x0F;
        }
        if let Some(hi) = out.get_mut(base.saturating_add(1)) {
            *hi = (byte >> 4) & 0x0F;
        }
    }
    out
}

fn pack_generic_nibbles(masks: &[u8; 32]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (pair_idx, dst) in out.iter_mut().enumerate() {
        let base = pair_idx.saturating_mul(2);
        let lo = masks.get(base).copied().unwrap_or(0) & 0x0F;
        let hi = masks.get(base.saturating_add(1)).copied().unwrap_or(0);
        *dst = lo.wrapping_add(hi << 4);
    }
    out
}

fn parse_stage_and_sph(common0: u32) -> Result<(MaxwellSphType, ShaderStage), ShaderError> {
    let sph_type = match common0 & 0x1F {
        1 => MaxwellSphType::Vtg,
        2 => MaxwellSphType::Ps,
        _ => {
            return Err(ShaderError::InvalidHeader {
                reason: "unsupported sph_type (expected 1=VTG or 2=PS)",
            });
        }
    };
    let stage = match (common0 >> 10) & 0x0F {
        1 => ShaderStage::Vertex,
        2 => ShaderStage::TessControl,
        3 => ShaderStage::TessEval,
        4 => ShaderStage::Geometry,
        5 => ShaderStage::Fragment,
        // Never in a guest header: `mesh::attach_mesh_state` writes these.
        6 => ShaderStage::Task,
        7 => ShaderStage::Mesh,
        _ => {
            return Err(ShaderError::InvalidHeader {
                reason: "unsupported shader_type in common0",
            });
        }
    };
    let matches = match sph_type {
        MaxwellSphType::Vtg => matches!(
            stage,
            ShaderStage::Vertex
                | ShaderStage::TessControl
                | ShaderStage::TessEval
                | ShaderStage::Geometry
                | ShaderStage::Task
                | ShaderStage::Mesh
        ),
        MaxwellSphType::Ps => stage == ShaderStage::Fragment,
    };
    if !matches {
        return Err(ShaderError::InvalidHeader {
            reason: "sph_type disagrees with shader_type",
        });
    }
    Ok((sph_type, stage))
}

impl MaxwellHeader {
    /// Parses an 80-byte Maxwell SPH header from the prefix of `bytes`.
    pub fn parse(bytes: &[u8]) -> Result<Self, ShaderError> {
        let header_slice =
            bytes
                .get(..MAXWELL_HEADER_BYTES)
                .ok_or(ShaderError::TruncatedStream {
                    expected_min: MAXWELL_HEADER_BYTES,
                    actual: bytes.len(),
                })?;
        let mut raw = [0u8; MAXWELL_HEADER_BYTES];
        raw.copy_from_slice(header_slice);

        let common0 = read_u32_le(&raw, 0).ok_or(ShaderError::InvalidHeader {
            reason: "missing common0",
        })?;
        let common1 = read_u32_le(&raw, 4).ok_or(ShaderError::InvalidHeader {
            reason: "missing common1",
        })?;
        let common2 = read_u32_le(&raw, 8).ok_or(ShaderError::InvalidHeader {
            reason: "missing common2",
        })?;
        let common3 = read_u32_le(&raw, 12).ok_or(ShaderError::InvalidHeader {
            reason: "missing common3",
        })?;
        let common4 = read_u32_le(&raw, 16).ok_or(ShaderError::InvalidHeader {
            reason: "missing common4",
        })?;

        let (sph_type, stage) = parse_stage_and_sph(common0)?;
        let version = u8::try_from((common0 >> 5) & 0x1F).unwrap_or(0);
        let mrt_enable = ((common0 >> 14) & 1) != 0;
        let kills_pixels = ((common0 >> 15) & 1) != 0;
        let does_global_store = ((common0 >> 16) & 1) != 0;
        let sass_version = u8::try_from((common0 >> 17) & 0x0F).unwrap_or(0);
        let does_load_or_store = ((common0 >> 26) & 1) != 0;
        let does_fp64 = ((common0 >> 27) & 1) != 0;

        let low = u64::from(common1 & 0x00FF_FFFF);
        let high = u64::from(common2 & 0x00FF_FFFF);
        let local_memory_size = low.wrapping_add(high << 24);
        let local_memory_crs_size = common3 & 0x00FF_FFFF;
        let gs_threads_per_input_primitive = u8::try_from((common2 >> 24) & 0xFF).unwrap_or(0);
        let gs_output_topology_raw = u8::try_from((common3 >> 24) & 0x0F).unwrap_or(0);
        let gs_max_output_vertices = u16::try_from(common4 & 0x0FFF).unwrap_or(0);

        let imap_systemb = raw.get(23).copied().unwrap_or(0);
        let imap_position_mask = imap_systemb >> 4;

        let (
            omap_position_mask,
            vtg_in_generic,
            vtg_out_generic,
            ps_imap_generic,
            ps_omap_target,
            ps_omap_sample_mask,
            ps_omap_depth,
        ) = match sph_type {
            MaxwellSphType::Vtg => {
                let imap_slice = raw.get(24..40).unwrap_or(&[]);
                let omap_sysb = raw.get(53).copied().unwrap_or(0);
                let omap_slice = raw.get(54..70).unwrap_or(&[]);
                (
                    omap_sysb >> 4,
                    unpack_generic_nibbles(imap_slice),
                    unpack_generic_nibbles(omap_slice),
                    [0u8; 32],
                    0,
                    false,
                    false,
                )
            }
            MaxwellSphType::Ps => {
                let mut ps_imap = [0u8; 32];
                if let Some(src) = raw.get(24..56) {
                    ps_imap.copy_from_slice(src);
                }
                let target = read_u32_le(&raw, 72).unwrap_or(0);
                let extra = read_u32_le(&raw, 76).unwrap_or(0);
                (
                    0,
                    [0u8; 32],
                    [0u8; 32],
                    ps_imap,
                    target,
                    (extra & 1) != 0,
                    ((extra >> 1) & 1) != 0,
                )
            }
        };

        Ok(Self {
            sph_type,
            version,
            stage,
            mrt_enable,
            kills_pixels,
            does_global_store,
            sass_version,
            does_load_or_store,
            does_fp64,
            local_memory_size,
            local_memory_crs_size,
            gs_threads_per_input_primitive,
            gs_output_topology_raw,
            gs_max_output_vertices,
            imap_position_mask,
            omap_position_mask,
            vtg_imap_generic: vtg_in_generic,
            vtg_omap_generic: vtg_out_generic,
            ps_imap_generic,
            ps_omap_target,
            ps_omap_sample_mask,
            ps_omap_depth,
            raw,
        })
    }

    /// `common0[24]`: the hardware copies the vertices of the primitive to the output of this
    /// Geometry shader.
    #[must_use]
    pub fn geometry_passthrough(&self) -> bool {
        self.stage == ShaderStage::Geometry && self.raw[3] & 1 != 0
    }

    /// Returns the 4-bit enabled RGBA component mask for pixel shader render target `rt` (`0..8`).
    #[must_use]
    pub fn ps_render_target_mask(&self, rt: u8) -> u8 {
        if rt >= 8 {
            return 0;
        }
        let shift = u32::from(rt).saturating_mul(4);
        u8::try_from((self.ps_omap_target >> shift) & 0x0F).unwrap_or(0)
    }

    /// Returns the 4 component interpolation modes for pixel shader generic attribute `attr` (`0..32`).
    #[must_use]
    pub fn ps_generic_imap(&self, attr: u8) -> [PixelImap; 4] {
        let byte = self
            .ps_imap_generic
            .get(usize::from(attr))
            .copied()
            .unwrap_or(0);
        [
            PixelImap::from_bits(byte),
            PixelImap::from_bits(byte >> 2),
            PixelImap::from_bits(byte >> 4),
            PixelImap::from_bits(byte >> 6),
        ]
    }

    /// Returns a 32-bit mask of active input generic attribute slots (`0..32`)
    /// declared in the SPH (`vtg_imap_generic` for VTG, `ps_imap_generic` for PS).
    #[must_use]
    pub fn active_generic_inputs_mask(&self) -> u32 {
        let mut mask = 0u32;
        for slot in 0..32u8 {
            let active = match self.sph_type {
                MaxwellSphType::Vtg => {
                    self.vtg_imap_generic
                        .get(usize::from(slot))
                        .copied()
                        .unwrap_or(0)
                        != 0
                }
                MaxwellSphType::Ps => self
                    .ps_generic_imap(slot)
                    .iter()
                    .any(|&m| m != PixelImap::Unused),
            };
            if active {
                mask |= 1u32 << slot;
            }
        }
        mask
    }

    /// Constructs a valid synthetic 80-byte VTG Vertex header for testing and golden fixtures.
    #[must_use]
    pub fn synthetic_vertex(
        input_generic_masks: &[(u8, u8)],
        output_position_mask: u8,
        output_generic_masks: &[(u8, u8)],
    ) -> [u8; MAXWELL_HEADER_BYTES] {
        let mut raw = [0u8; MAXWELL_HEADER_BYTES];
        // sph_type=1 (VTG), version=3, shader_type=1 (Vertex), sass_version=1
        let common0: u32 = 1u32
            .wrapping_add(3 << 5)
            .wrapping_add(1 << 10)
            .wrapping_add(1 << 17);
        if let Some(dst) = raw.get_mut(0..4) {
            dst.copy_from_slice(&common0.to_le_bytes());
        }

        let mut imap = [0u8; 32];
        for &(slot, mask) in input_generic_masks {
            if let Some(dst) = imap.get_mut(usize::from(slot)) {
                *dst = mask & 0x0F;
            }
        }
        let packed_in = pack_generic_nibbles(&imap);
        if let Some(dst) = raw.get_mut(24..40) {
            dst.copy_from_slice(&packed_in);
        }

        if let Some(sysb) = raw.get_mut(53) {
            *sysb = output_position_mask << 4;
        }

        let mut omap = [0u8; 32];
        for &(slot, mask) in output_generic_masks {
            if let Some(dst) = omap.get_mut(usize::from(slot)) {
                *dst = mask;
            }
        }
        let packed_out = pack_generic_nibbles(&omap);
        if let Some(dst) = raw.get_mut(54..70) {
            dst.copy_from_slice(&packed_out);
        }
        raw
    }

    /// Returns the parsed Geometry shader output topology (`common3[27:24]`).
    #[must_use]
    pub const fn gs_output_topology(&self) -> Option<GeometryOutputTopology> {
        GeometryOutputTopology::from_sph_raw(self.gs_output_topology_raw)
    }

    /// Returns the effective Geometry shader invocation count (`common2[31:24].max(1)`).
    #[must_use]
    pub const fn gs_invocations(&self) -> u32 {
        if self.gs_threads_per_input_primitive == 0 {
            1
        } else {
            self.gs_threads_per_input_primitive as u32
        }
    }

    /// Constructs a valid synthetic 80-byte VTG Geometry header for testing.
    #[must_use]
    pub fn synthetic_geometry(
        output_topology: GeometryOutputTopology,
        max_output_vertices: u16,
        invocations: u8,
        output_position_mask: u8,
    ) -> [u8; MAXWELL_HEADER_BYTES] {
        let mut raw = [0u8; MAXWELL_HEADER_BYTES];
        // sph_type=1 (VTG), version=3, shader_type=4 (Geometry), sass_version=1
        let common0: u32 = 1u32
            .wrapping_add(3 << 5)
            .wrapping_add(4 << 10)
            .wrapping_add(1 << 17);
        let common2: u32 = u32::from(invocations) << 24;
        let common3: u32 = u32::from(output_topology.to_sph_raw()) << 24;
        let common4: u32 = u32::from(max_output_vertices & 0x0FFF);
        if let Some(dst) = raw.get_mut(0..4) {
            dst.copy_from_slice(&common0.to_le_bytes());
        }
        if let Some(dst) = raw.get_mut(8..12) {
            dst.copy_from_slice(&common2.to_le_bytes());
        }
        if let Some(dst) = raw.get_mut(12..16) {
            dst.copy_from_slice(&common3.to_le_bytes());
        }
        if let Some(dst) = raw.get_mut(16..20) {
            dst.copy_from_slice(&common4.to_le_bytes());
        }
        if let Some(sysb) = raw.get_mut(53) {
            *sysb = output_position_mask << 4;
        }
        raw
    }

    /// Constructs a valid synthetic 80-byte VTG Tessellation Control header for testing.
    #[must_use]
    pub fn synthetic_tess_control(output_vertices: u8) -> [u8; MAXWELL_HEADER_BYTES] {
        let mut raw = [0u8; MAXWELL_HEADER_BYTES];
        // sph_type=1 (VTG), version=3, shader_type=2 (TessControl), sass_version=1
        let common0: u32 = 1u32
            .wrapping_add(3 << 5)
            .wrapping_add(2 << 10)
            .wrapping_add(1 << 17);
        let common2: u32 = u32::from(output_vertices) << 24;
        if let Some(dst) = raw.get_mut(0..4) {
            dst.copy_from_slice(&common0.to_le_bytes());
        }
        if let Some(dst) = raw.get_mut(8..12) {
            dst.copy_from_slice(&common2.to_le_bytes());
        }
        raw
    }

    /// Constructs a valid synthetic 80-byte VTG Tessellation Evaluation header for testing.
    #[must_use]
    pub fn synthetic_tess_eval(output_position_mask: u8) -> [u8; MAXWELL_HEADER_BYTES] {
        let mut raw = [0u8; MAXWELL_HEADER_BYTES];
        // sph_type=1 (VTG), version=3, shader_type=3 (TessEval), sass_version=1
        let common0: u32 = 1u32
            .wrapping_add(3 << 5)
            .wrapping_add(3 << 10)
            .wrapping_add(1 << 17);
        if let Some(dst) = raw.get_mut(0..4) {
            dst.copy_from_slice(&common0.to_le_bytes());
        }
        if let Some(sysb) = raw.get_mut(53) {
            *sysb = output_position_mask << 4;
        }
        raw
    }

    /// Constructs a valid synthetic 80-byte PS Fragment header for testing and golden fixtures.
    #[must_use]
    pub fn synthetic_fragment(
        input_generic_imap: &[(u8, [PixelImap; 4])],
        output_target_mask: u32,
        kills_pixels: bool,
    ) -> [u8; MAXWELL_HEADER_BYTES] {
        let mut raw = [0u8; MAXWELL_HEADER_BYTES];
        // sph_type=2 (PS), version=3, shader_type=5 (Fragment), kills_pixels, sass_version=1
        let common0: u32 = 2u32
            .wrapping_add(3 << 5)
            .wrapping_add(5 << 10)
            .wrapping_add(u32::from(kills_pixels) << 15)
            .wrapping_add(1 << 17);
        if let Some(dst) = raw.get_mut(0..4) {
            dst.copy_from_slice(&common0.to_le_bytes());
        }

        for &(slot, modes) in input_generic_imap {
            let packed = (modes[0] as u8)
                .wrapping_add((modes[1] as u8) << 2)
                .wrapping_add((modes[2] as u8) << 4)
                .wrapping_add((modes[3] as u8) << 6);
            if let Some(dst) = raw.get_mut(24usize.saturating_add(usize::from(slot))) {
                *dst = packed;
            }
        }
        if let Some(dst) = raw.get_mut(72..76) {
            dst.copy_from_slice(&output_target_mask.to_le_bytes());
        }
        raw
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_vertex_header_extracts_fields_and_masks() {
        let mut raw = MaxwellHeader::synthetic_vertex(&[(0, 0xF5), (1, 0xF3)], 0xFF, &[(0, 0xF5)]);
        raw[4..8].copy_from_slice(&0xAA00_0100u32.to_le_bytes());
        raw[8..12].copy_from_slice(&0xBB00_0002u32.to_le_bytes());
        raw[12..16].copy_from_slice(&0xCC00_0040u32.to_le_bytes());
        raw[23] = 0x5A;
        // Verify VTG SPH byte offsets per program_header.h: omap_systemb=53, omap_generic_vector=54..70.
        assert_eq!(raw[53], 0xF0);
        assert_eq!(raw[54], 0x05);
        assert_eq!(raw[51], 0x00);
        assert_eq!(raw[52], 0x00);

        let hdr = MaxwellHeader::parse(&raw).expect("valid vertex header");
        assert_eq!(hdr.sph_type, MaxwellSphType::Vtg);
        assert_eq!(hdr.version, 3);
        assert_eq!(hdr.stage, ShaderStage::Vertex);
        assert!(!hdr.mrt_enable);
        assert!(!hdr.kills_pixels);
        assert!(!hdr.does_global_store);
        assert!(!hdr.does_load_or_store);
        assert!(!hdr.does_fp64);
        assert_eq!(hdr.sass_version, 1);
        assert_eq!(hdr.local_memory_size, 0x100 | (0x2u64 << 24));
        assert_eq!(hdr.local_memory_crs_size, 0x40);
        assert_eq!(hdr.imap_position_mask, 0x5);
        assert_eq!(hdr.omap_position_mask, 0xF);
        assert_eq!(hdr.vtg_imap_generic[0], 0x5);
        assert_eq!(hdr.vtg_imap_generic[1], 0x3);
        assert_eq!(hdr.vtg_omap_generic[0], 0x5);
    }

    #[test]
    fn parse_fragment_header_extracts_imap_and_targets() {
        let raw = MaxwellHeader::synthetic_fragment(
            &[(
                0,
                [
                    PixelImap::Unused,
                    PixelImap::Constant,
                    PixelImap::Perspective,
                    PixelImap::ScreenLinear,
                ],
            )],
            0x0000_000F,
            true,
        );
        let hdr = MaxwellHeader::parse(&raw).expect("valid fragment header");
        assert_eq!(hdr.sph_type, MaxwellSphType::Ps);
        assert_eq!(hdr.version, 3);
        assert_eq!(hdr.stage, ShaderStage::Fragment);
        assert_eq!(hdr.sass_version, 1);
        assert!(hdr.kills_pixels);
        assert_eq!(hdr.ps_render_target_mask(0), 0xF);
        assert_eq!(hdr.ps_render_target_mask(1), 0x0);
        assert_eq!(hdr.ps_render_target_mask(8), 0x0);
        assert_eq!(
            hdr.ps_generic_imap(0),
            [
                PixelImap::Unused,
                PixelImap::Constant,
                PixelImap::Perspective,
                PixelImap::ScreenLinear,
            ]
        );
    }

    #[test]
    fn parse_rejects_truncated_and_invalid_headers() {
        assert_eq!(
            MaxwellHeader::parse(&[0u8; 79]),
            Err(ShaderError::TruncatedStream {
                expected_min: 80,
                actual: 79,
            })
        );

        let mut bad_sph = [0u8; 80];
        bad_sph[0..4].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            MaxwellHeader::parse(&bad_sph),
            Err(ShaderError::InvalidHeader { .. })
        ));

        let mut bad_stage = [0u8; 80];
        bad_stage[0..4].copy_from_slice(&(1u32 | (9 << 10)).to_le_bytes());
        assert!(matches!(
            MaxwellHeader::parse(&bad_stage),
            Err(ShaderError::InvalidHeader { .. })
        ));

        // Mismatched sph_type=1 (VTG) with shader_type=5 (Fragment)
        let mut mismatch = [0u8; 80];
        mismatch[0..4].copy_from_slice(&(1u32 | (5 << 10)).to_le_bytes());
        assert!(matches!(
            MaxwellHeader::parse(&mismatch),
            Err(ShaderError::InvalidHeader { .. })
        ));

        // Mismatched sph_type=2 (PS) with shader_type=1 (Vertex)
        let mut mismatch2 = [0u8; 80];
        mismatch2[0..4].copy_from_slice(&(2u32 | (1 << 10)).to_le_bytes());
        assert!(matches!(
            MaxwellHeader::parse(&mismatch2),
            Err(ShaderError::InvalidHeader { .. })
        ));
    }

    #[test]
    fn parse_all_vtg_stages_and_ps_flags() {
        for (ty_bits, expected_stage) in [
            (2u32, ShaderStage::TessControl),
            (3u32, ShaderStage::TessEval),
            (4u32, ShaderStage::Geometry),
        ] {
            let mut raw = [0u8; 80];
            let c0 = 1u32 | (ty_bits << 10) | (1 << 14) | (1 << 16);
            raw[0..4].copy_from_slice(&c0.to_le_bytes());
            raw[23] = 0xF0;
            let hdr = MaxwellHeader::parse(&raw).unwrap();
            assert_eq!(hdr.stage, expected_stage);
            assert!(hdr.mrt_enable);
            assert!(hdr.does_global_store);
            assert_eq!(hdr.imap_position_mask, 0xF);
        }

        let mut ps_raw = MaxwellHeader::synthetic_fragment(&[], 0x0000_00F0, false);
        ps_raw[76..80].copy_from_slice(&0xFFFF_FFFCu32.to_le_bytes());
        let ps_none = MaxwellHeader::parse(&ps_raw).unwrap();
        assert!(!ps_none.ps_omap_sample_mask);
        assert!(!ps_none.ps_omap_depth);

        ps_raw[76..80].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        let ps = MaxwellHeader::parse(&ps_raw).unwrap();
        assert_eq!(ps.ps_render_target_mask(0), 0x0);
        assert_eq!(ps.ps_render_target_mask(1), 0xF);
        assert!(ps.ps_omap_sample_mask);
        assert!(ps.ps_omap_depth);

        // Isolate common0[26] (does_load_or_store) and common0[27] (does_fp64).
        let mut ls_raw = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
        let base_c0 = u32::from_le_bytes(ls_raw[0..4].try_into().unwrap());
        ls_raw[0..4].copy_from_slice(&(base_c0 | (1u32 << 26)).to_le_bytes());
        let ls_hdr = MaxwellHeader::parse(&ls_raw).unwrap();
        assert!(ls_hdr.does_load_or_store);
        assert!(!ls_hdr.does_fp64);

        ls_raw[0..4].copy_from_slice(&(base_c0 | (1u32 << 27)).to_le_bytes());
        let fp64_hdr = MaxwellHeader::parse(&ls_raw).unwrap();
        assert!(!fp64_hdr.does_load_or_store);
        assert!(fp64_hdr.does_fp64);

        let tcs_raw = MaxwellHeader::synthetic_tess_control(5);
        let tcs_c0 = u32::from_le_bytes(tcs_raw[0..4].try_into().unwrap());
        assert_eq!((tcs_c0 >> 5) & 0x1F, 3);
        assert_eq!((tcs_c0 >> 17) & 0xF, 1);
        let tcs_hdr = MaxwellHeader::parse(&tcs_raw).unwrap();
        assert_eq!(tcs_hdr.stage, ShaderStage::TessControl);
        assert_eq!(tcs_hdr.gs_threads_per_input_primitive, 5);

        let eval_raw = MaxwellHeader::synthetic_tess_eval(0xF);
        let eval_c0 = u32::from_le_bytes(eval_raw[0..4].try_into().unwrap());
        assert_eq!((eval_c0 >> 5) & 0x1F, 3);
        assert_eq!((eval_c0 >> 17) & 0xF, 1);
        assert_eq!(eval_raw[53], 0xF0);
        let eval_hdr = MaxwellHeader::parse(&eval_raw).unwrap();
        assert_eq!(eval_hdr.stage, ShaderStage::TessEval);
        assert_eq!(eval_hdr.omap_position_mask, 0xF);
    }
}
