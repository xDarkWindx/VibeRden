//! The bytes that a translated shader is kept as between two runs of a game.
//!
//! They are only for the translator that wrote them: whoever keeps them starts anew when
//! [`TRANSLATOR_SOURCES`] is another one.

use std::collections::BTreeMap;

use crate::contract::{ShaderCacheKey, ShaderStage, TranslateResult, TranslateStats};
use crate::header::PixelImap;
use crate::ir::{
    AttrId, BindlessMeta, CbufBinding, PointerArray, ResourceInfo, SsboBinding, SsboWriteExtent,
    StorageImageBinding, StorageImageDim, StorageImageFormat, StorageImageHandle, SysVal,
    TexTarget, Texture2dBinding,
};

/// Changes with the source of this crate, which is all that a translation depends on besides the
/// shader and its configuration.
pub const TRANSLATOR_SOURCES: u64 = include!(concat!(env!("OUT_DIR"), "/translator_sources.rs"));

trait Saved: Sized {
    fn put(&self, out: &mut Vec<u8>);
    /// Takes the value from the front of `from`. `None` if that is not one.
    fn take(from: &mut &[u8]) -> Option<Self>;
}

macro_rules! saved_number {
    ($($kind:ty),*) => { $(
        impl Saved for $kind {
            fn put(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }

            fn take(from: &mut &[u8]) -> Option<Self> {
                let (bytes, rest) = from.split_first_chunk()?;
                *from = rest;
                Some(Self::from_le_bytes(*bytes))
            }
        }
    )* };
}

/// Every field is named, so one that is added does not compile until it is saved too.
macro_rules! saved_struct {
    ($kind:ident { $($field:ident),* $(,)? }) => {
        impl Saved for $kind {
            fn put(&self, out: &mut Vec<u8>) {
                let Self { $($field),* } = self;
                $( $field.put(out); )*
            }

            fn take(from: &mut &[u8]) -> Option<Self> {
                Some(Self { $( $field: Saved::take(from)? ),* })
            }
        }
    };
}

macro_rules! saved_enum {
    ($kind:ident { $($tag:literal => $variant:ident $(($($value:ident),*))?),* $(,)? }) => {
        impl Saved for $kind {
            fn put(&self, out: &mut Vec<u8>) {
                match self {
                    $( Self::$variant $(($($value),*))? => {
                        out.push($tag);
                        $( $( $value.put(out); )* )?
                    } )*
                }
            }

            fn take(from: &mut &[u8]) -> Option<Self> {
                match u8::take(from)? {
                    $( $tag => {
                        $( $( let $value = Saved::take(from)?; )* )?
                        Some(Self::$variant $(($($value),*))?)
                    } )*
                    _ => None,
                }
            }
        }
    };
}

saved_number!(u8, u32);

impl Saved for bool {
    fn put(&self, out: &mut Vec<u8>) {
        out.push(u8::from(*self));
    }

    fn take(from: &mut &[u8]) -> Option<Self> {
        match u8::take(from)? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
}

impl<T: Saved> Saved for Option<T> {
    fn put(&self, out: &mut Vec<u8>) {
        self.is_some().put(out);
        if let Some(value) = self {
            value.put(out);
        }
    }

    fn take(from: &mut &[u8]) -> Option<Self> {
        if bool::take(from)? {
            T::take(from).map(Some)
        } else {
            Some(None)
        }
    }
}

impl<T: Saved> Saved for Vec<T> {
    fn put(&self, out: &mut Vec<u8>) {
        u32::try_from(self.len()).unwrap_or(u32::MAX).put(out);
        for value in self {
            value.put(out);
        }
    }

    fn take(from: &mut &[u8]) -> Option<Self> {
        let len = usize::try_from(u32::take(from)?).ok()?;
        // Everything takes a byte at least, so no length makes this reserve more than there is.
        if len > from.len() {
            return None;
        }
        let mut values = Self::with_capacity(len);
        for _ in 0..len {
            values.push(T::take(from)?);
        }
        Some(values)
    }
}

impl Saved for [u32; 3] {
    fn put(&self, out: &mut Vec<u8>) {
        for value in self {
            value.put(out);
        }
    }

    fn take(from: &mut &[u8]) -> Option<Self> {
        Some([u32::take(from)?, u32::take(from)?, u32::take(from)?])
    }
}

impl Saved for BTreeMap<u8, PixelImap> {
    fn put(&self, out: &mut Vec<u8>) {
        u32::try_from(self.len()).unwrap_or(u32::MAX).put(out);
        for (location, mode) in self {
            location.put(out);
            mode.put(out);
        }
    }

    fn take(from: &mut &[u8]) -> Option<Self> {
        let mut map = Self::new();
        for _ in 0..u32::take(from)? {
            let location = u8::take(from)?;
            map.insert(location, PixelImap::take(from)?);
        }
        Some(map)
    }
}

impl Saved for ShaderCacheKey {
    fn put(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.0);
    }

    fn take(from: &mut &[u8]) -> Option<Self> {
        let (bytes, rest) = from.split_first_chunk()?;
        *from = rest;
        Some(Self(*bytes))
    }
}

impl Saved for TranslateStats {
    fn put(&self, out: &mut Vec<u8>) {
        // The alerts are of the run that translated the shader, and were told then.
        let Self {
            instructions_decoded,
            ir_nodes,
            unknown_opcodes_mitigated,
            watchdog_alerts: _,
        } = self;
        instructions_decoded.put(out);
        ir_nodes.put(out);
        unknown_opcodes_mitigated.put(out);
    }

    fn take(from: &mut &[u8]) -> Option<Self> {
        Some(Self {
            instructions_decoded: u32::take(from)?,
            ir_nodes: u32::take(from)?,
            unknown_opcodes_mitigated: u32::take(from)?,
            watchdog_alerts: Vec::new(),
        })
    }
}

saved_enum!(ShaderStage {
    0 => Vertex,
    1 => TessControl,
    2 => TessEval,
    3 => Geometry,
    4 => Fragment,
    5 => Compute,
    6 => Task,
    7 => Mesh,
});
saved_enum!(PixelImap {
    0 => Unused,
    1 => Constant,
    2 => Perspective,
    3 => ScreenLinear,
});
saved_enum!(AttrId {
    0 => Position(component),
    1 => PointSize,
    2 => PointCoord(component),
    3 => Generic(location, component),
    4 => ColorTarget(target, component),
    5 => FragDepth,
    6 => SampleMask,
    7 => ClipDistance(plane),
    8 => Layer,
    9 => ViewportIndex,
    10 => PrimitiveId,
    11 => TessLevelOuter(edge),
    12 => TessLevelInner(edge),
    13 => TessCoord(component),
    14 => PatchGeneric(location, component),
});
saved_enum!(SysVal {
    0 => VertexIndex,
    1 => InstanceIndex,
    2 => SubgroupLocalInvocationId,
    3 => SubgroupEqMask,
    4 => SubgroupLtMask,
    5 => SubgroupLeMask,
    6 => SubgroupGtMask,
    7 => SubgroupGeMask,
    8 => LocalInvocationId(axis),
    9 => WorkgroupId(axis),
    10 => InvocationId,
    11 => FrontFacing,
    12 => SampleId,
    13 => HelperInvocation,
    14 => PatchVertices,
    15 => QuadLane,
});
saved_enum!(TexTarget {
    0 => Color1D,
    1 => ColorArray1D,
    2 => Color2D,
    3 => ColorArray2D,
    4 => Color2DMs,
    5 => ColorArray2DMs,
    6 => Color3D,
    7 => ColorCube,
    8 => ColorArrayCube,
});
saved_enum!(StorageImageDim {
    0 => Dim1D,
    1 => Buffer1D,
    2 => Array1D,
    3 => Dim2D,
    4 => Array2D,
    5 => Dim3D,
});
saved_enum!(StorageImageFormat {
    0 => Unknown,
    1 => R8ui,
    2 => R8i,
    3 => R16ui,
    4 => R16i,
    5 => R32ui,
    6 => R32i,
    7 => Rg32ui,
    8 => Rgba32ui,
    9 => R32f,
    10 => Rgba16f,
    11 => Rgba32f,
    12 => Rgba8,
});
saved_struct!(CbufBinding {
    binding,
    descriptor_binding,
    max_byte_offset,
});
saved_struct!(Texture2dBinding {
    binding,
    cbuf_binding,
    cbuf_byte_offset,
    target,
    query_only,
});
saved_struct!(SsboWriteExtent {
    bounded,
    const_end,
    local_stride,
    group_stride,
});
saved_struct!(PointerArray {
    first,
    stride,
    entry,
});
saved_struct!(SsboBinding {
    binding,
    cbuf_binding,
    cbuf_byte_offset,
    writable,
    min_byte_range,
    write_extent,
    array,
    size_follows,
});
saved_struct!(StorageImageHandle {
    cbuf_binding,
    cbuf_byte_offset,
});
saved_struct!(StorageImageBinding {
    binding,
    handle,
    dim,
    format,
    readable,
    writable,
});
saved_struct!(BindlessMeta {
    uses_buffer_device_address,
    uses_descriptor_indexing,
    storage_buffers,
    dynamic_pointer_tables,
});
saved_struct!(ResourceInfo {
    bindless_heap_bindings,
    cbufs,
    dynamic_cbuf_mask,
    textures_2d,
    ssbos,
    uses_ssbo_writes,
    storage_images,
    uses_storage_image_writes,
    local_mem_words,
    shared_mem_words,
    input_attrs,
    output_attrs,
    input_generic_imap,
    sys_vals,
    uses_discard,
    emits_vertices,
    ignores_shading_rate,
    bindless,
});
saved_struct!(TranslateResult {
    cache_key,
    stage,
    resources,
    stats,
    spirv,
});

impl TranslateResult {
    /// Adds the shader to `out`, as [`Self::from_saved`] reads it.
    pub fn save(&self, out: &mut Vec<u8>) {
        self.put(out);
    }

    /// The shader that [`Self::save`] made `bytes` of, without the alerts of its translation.
    #[must_use]
    pub fn from_saved(mut bytes: &[u8]) -> Option<Self> {
        let shader = Self::take(&mut bytes)?;
        bytes.is_empty().then_some(shader)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A shader with a value in every field, and every kind of input, system value and target.
    fn shader() -> TranslateResult {
        let handle = |cbuf_binding| StorageImageHandle {
            cbuf_binding,
            cbuf_byte_offset: 0x120,
        };
        let image = |dim, format| StorageImageBinding {
            binding: 3,
            handle: handle(Some(2)),
            dim,
            format,
            readable: true,
            writable: false,
        };
        let texture = |target| Texture2dBinding {
            binding: 5,
            cbuf_binding: None,
            cbuf_byte_offset: 0x40,
            target,
            query_only: true,
        };
        TranslateResult {
            cache_key: ShaderCacheKey([7; 32]),
            stage: ShaderStage::Fragment,
            resources: ResourceInfo {
                bindless_heap_bindings: 5,
                cbufs: vec![CbufBinding {
                    binding: 1,
                    descriptor_binding: 2,
                    max_byte_offset: 0x1_0000,
                }],
                dynamic_cbuf_mask: 0x3_0001,
                textures_2d: vec![
                    texture(TexTarget::Color1D),
                    texture(TexTarget::ColorArray1D),
                    texture(TexTarget::Color2D),
                    texture(TexTarget::ColorArray2D),
                    texture(TexTarget::Color2DMs),
                    texture(TexTarget::ColorArray2DMs),
                    texture(TexTarget::Color3D),
                    texture(TexTarget::ColorCube),
                    texture(TexTarget::ColorArrayCube),
                ],
                ssbos: vec![SsboBinding {
                    binding: 4,
                    cbuf_binding: 0,
                    cbuf_byte_offset: 0x110,
                    writable: true,
                    min_byte_range: 64,
                    write_extent: SsboWriteExtent {
                        bounded: true,
                        const_end: 9,
                        local_stride: [1, 2, 3],
                        group_stride: [4, 5, 6],
                    },
                    array: Some(PointerArray {
                        first: 8,
                        stride: 16,
                        entry: Some(11),
                    }),
                    size_follows: true,
                }],
                uses_ssbo_writes: true,
                storage_images: vec![
                    image(StorageImageDim::Dim1D, StorageImageFormat::Unknown),
                    image(StorageImageDim::Buffer1D, StorageImageFormat::R8ui),
                    image(StorageImageDim::Array1D, StorageImageFormat::R8i),
                    image(StorageImageDim::Dim2D, StorageImageFormat::R16ui),
                    image(StorageImageDim::Array2D, StorageImageFormat::R16i),
                    image(StorageImageDim::Dim3D, StorageImageFormat::R32ui),
                    image(StorageImageDim::Dim2D, StorageImageFormat::R32i),
                    image(StorageImageDim::Dim2D, StorageImageFormat::Rg32ui),
                    image(StorageImageDim::Dim2D, StorageImageFormat::Rgba32ui),
                    image(StorageImageDim::Dim2D, StorageImageFormat::R32f),
                    image(StorageImageDim::Dim2D, StorageImageFormat::Rgba16f),
                    image(StorageImageDim::Dim2D, StorageImageFormat::Rgba32f),
                    image(StorageImageDim::Dim2D, StorageImageFormat::Rgba8),
                ],
                uses_storage_image_writes: true,
                local_mem_words: 12,
                shared_mem_words: 13,
                input_attrs: vec![
                    AttrId::Position(1),
                    AttrId::PointSize,
                    AttrId::PointCoord(1),
                    AttrId::Generic(2, 3),
                    AttrId::ColorTarget(4, 1),
                    AttrId::FragDepth,
                    AttrId::SampleMask,
                    AttrId::ClipDistance(6),
                ],
                output_attrs: vec![
                    AttrId::Layer,
                    AttrId::ViewportIndex,
                    AttrId::PrimitiveId,
                    AttrId::TessLevelOuter(3),
                    AttrId::TessLevelInner(1),
                    AttrId::TessCoord(2),
                    AttrId::PatchGeneric(9, 2),
                ],
                input_generic_imap: BTreeMap::from([
                    (0, PixelImap::Unused),
                    (3, PixelImap::Constant),
                    (4, PixelImap::Perspective),
                    (9, PixelImap::ScreenLinear),
                ]),
                sys_vals: vec![
                    SysVal::VertexIndex,
                    SysVal::InstanceIndex,
                    SysVal::SubgroupLocalInvocationId,
                    SysVal::SubgroupEqMask,
                    SysVal::SubgroupLtMask,
                    SysVal::SubgroupLeMask,
                    SysVal::SubgroupGtMask,
                    SysVal::SubgroupGeMask,
                    SysVal::LocalInvocationId(2),
                    SysVal::WorkgroupId(1),
                    SysVal::InvocationId,
                    SysVal::FrontFacing,
                    SysVal::SampleId,
                    SysVal::HelperInvocation,
                    SysVal::PatchVertices,
                ],
                uses_discard: true,
                emits_vertices: true,
                ignores_shading_rate: true,
                bindless: BindlessMeta {
                    uses_buffer_device_address: true,
                    uses_descriptor_indexing: true,
                    storage_buffers: vec![1, 8],
                    dynamic_pointer_tables: 3,
                },
            },
            spirv: vec![crate::SPIRV_MAGIC, 0x0001_0300, 0, 77, 0],
            stats: TranslateStats {
                instructions_decoded: 21,
                ir_nodes: 22,
                unknown_opcodes_mitigated: 23,
                watchdog_alerts: Vec::new(),
            },
        }
    }

    #[test]
    fn a_shader_comes_back_as_it_was_saved() {
        let mut shader = shader();
        for stage in [
            ShaderStage::Vertex,
            ShaderStage::TessControl,
            ShaderStage::TessEval,
            ShaderStage::Geometry,
            ShaderStage::Fragment,
            ShaderStage::Compute,
            ShaderStage::Task,
            ShaderStage::Mesh,
        ] {
            shader.stage = stage;
            let mut bytes = Vec::new();
            shader.save(&mut bytes);
            assert_eq!(TranslateResult::from_saved(&bytes).as_ref(), Some(&shader));
        }
    }

    #[test]
    fn bytes_that_are_not_a_whole_shader_are_refused() {
        let mut bytes = Vec::new();
        shader().save(&mut bytes);
        for len in 0..bytes.len() {
            assert_eq!(TranslateResult::from_saved(&bytes[..len]), None, "{len}");
        }
        bytes.push(0);
        assert_eq!(TranslateResult::from_saved(&bytes), None);
        // No stage has this number, and no list is this long.
        assert_eq!(ShaderStage::take(&mut &[8][..]), None);
        assert_eq!(bool::take(&mut &[2][..]), None);
        assert_eq!(Vec::<u32>::take(&mut &[0xFF; 12][..]), None);
    }
}
