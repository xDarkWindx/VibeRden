//! Deterministic SPIR-V 1.3 type interner (`SpvTypeKey`) and capability bitset (`SpvCapabilities`).
//!
//! Insertion-order `Vec` arena guarantees deterministic `OpType*` order; the companion `HashMap`
//! is strictly O(1) lookup-only and is NEVER iterated during SPIR-V emission.

use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;

use crate::backend::spirv::ops::{
    CAP_ATOMIC_FLOAT32_ADD_EXT, CAP_CLIP_DISTANCE, CAP_DEMOTE_TO_HELPER_INVOCATION,
    CAP_DENORM_FLUSH_TO_ZERO, CAP_DERIVATIVE_CONTROL, CAP_DRAW_PARAMETERS, CAP_FLOAT16,
    CAP_GEOMETRY, CAP_GROUP_NON_UNIFORM, CAP_GROUP_NON_UNIFORM_BALLOT,
    CAP_GROUP_NON_UNIFORM_SHUFFLE, CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE,
    CAP_GROUP_NON_UNIFORM_VOTE, CAP_IMAGE_1D, CAP_IMAGE_BUFFER, CAP_IMAGE_GATHER_EXTENDED,
    CAP_IMAGE_QUERY, CAP_MESH_SHADING_EXT, CAP_MULTI_VIEWPORT, CAP_SAMPLE_RATE_SHADING,
    CAP_SAMPLED_1D, CAP_SAMPLED_BUFFER, CAP_SAMPLED_CUBE_ARRAY,
    CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING, CAP_SHADER, CAP_SHADER_NON_UNIFORM,
    CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT, CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
    CAP_STORAGE_IMAGE_EXTENDED_FORMATS, CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT,
    CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT, CAP_TESSELLATION, CAP_TRANSFORM_FEEDBACK,
    OP_CAPABILITY, OP_TYPE_ARRAY, OP_TYPE_FLOAT, OP_TYPE_IMAGE, OP_TYPE_INT, OP_TYPE_POINTER,
    OP_TYPE_RUNTIME_ARRAY, OP_TYPE_SAMPLED_IMAGE, OP_TYPE_SAMPLER, OP_TYPE_STRUCT, OP_TYPE_VECTOR,
    push_op,
};

/// Dense bitset of SPIR-V capabilities emitted in fixed deterministic bit order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SpvCapabilities(u64);

impl SpvCapabilities {
    pub(super) const SHADER: u64 = 1;
    pub(super) const GROUP_NON_UNIFORM: u64 = 1 << 1;
    pub(super) const IMAGE_QUERY: u64 = 1 << 2;
    pub(super) const ATOMIC_FLOAT32_ADD_EXT: u64 = 1 << 3;
    pub(super) const SAMPLED_1D: u64 = 1 << 4;
    pub(super) const SAMPLED_CUBE_ARRAY: u64 = 1 << 5;
    pub(super) const IMAGE_GATHER_EXTENDED: u64 = 1 << 6;
    pub(super) const CLIP_DISTANCE: u64 = 1 << 7;
    pub(super) const GEOMETRY: u64 = 1 << 8;
    pub(super) const MULTI_VIEWPORT: u64 = 1 << 9;
    pub(super) const SHADER_VIEWPORT_INDEX_LAYER_EXT: u64 = 1 << 10;
    pub(super) const IMAGE_1D: u64 = 1 << 11;
    pub(super) const IMAGE_BUFFER: u64 = 1 << 12;
    pub(super) const STORAGE_IMAGE_EXTENDED_FORMATS: u64 = 1 << 13;
    pub(super) const STORAGE_IMAGE_READ_WITHOUT_FORMAT: u64 = 1 << 14;
    pub(super) const STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u64 = 1 << 15;
    pub(super) const GROUP_NON_UNIFORM_VOTE: u64 = 1 << 16;
    pub(super) const GROUP_NON_UNIFORM_BALLOT: u64 = 1 << 17;
    pub(super) const GROUP_NON_UNIFORM_SHUFFLE: u64 = 1 << 18;
    pub(super) const GROUP_NON_UNIFORM_SHUFFLE_RELATIVE: u64 = 1 << 19;
    pub(super) const TESSELLATION: u64 = 1 << 20;
    pub(super) const SAMPLE_RATE_SHADING: u64 = 1 << 21;
    pub(super) const SAMPLED_BUFFER: u64 = 1 << 22;
    pub(super) const DEMOTE_TO_HELPER_INVOCATION: u64 = 1 << 23;
    pub(super) const SHADER_NON_UNIFORM: u64 = 1 << 24;
    pub(super) const SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u64 = 1 << 25;
    pub(super) const FLOAT16: u64 = 1 << 26;
    pub(super) const DRAW_PARAMETERS: u64 = 1 << 27;
    pub(super) const DENORM_FLUSH_TO_ZERO: u64 = 1 << 28;
    pub(super) const TRANSFORM_FEEDBACK: u64 = 1 << 29;

    pub(super) const MESH_SHADING_EXT: u64 = 1 << 30;
    pub(super) const STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u64 = 1 << 31;

    pub(super) const DERIVATIVE_CONTROL: u64 = 1 << 32;

    const ORDERED_CAPS: [(u64, u32); 33] = [
        (Self::SHADER, CAP_SHADER),
        (Self::GROUP_NON_UNIFORM, CAP_GROUP_NON_UNIFORM),
        (Self::IMAGE_QUERY, CAP_IMAGE_QUERY),
        (Self::ATOMIC_FLOAT32_ADD_EXT, CAP_ATOMIC_FLOAT32_ADD_EXT),
        (Self::SAMPLED_1D, CAP_SAMPLED_1D),
        (Self::SAMPLED_CUBE_ARRAY, CAP_SAMPLED_CUBE_ARRAY),
        (Self::IMAGE_GATHER_EXTENDED, CAP_IMAGE_GATHER_EXTENDED),
        (Self::CLIP_DISTANCE, CAP_CLIP_DISTANCE),
        (Self::GEOMETRY, CAP_GEOMETRY),
        (Self::MULTI_VIEWPORT, CAP_MULTI_VIEWPORT),
        (
            Self::SHADER_VIEWPORT_INDEX_LAYER_EXT,
            CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT,
        ),
        (Self::IMAGE_1D, CAP_IMAGE_1D),
        (Self::IMAGE_BUFFER, CAP_IMAGE_BUFFER),
        (
            Self::STORAGE_IMAGE_EXTENDED_FORMATS,
            CAP_STORAGE_IMAGE_EXTENDED_FORMATS,
        ),
        (
            Self::STORAGE_IMAGE_READ_WITHOUT_FORMAT,
            CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT,
        ),
        (
            Self::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
            CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
        ),
        (Self::GROUP_NON_UNIFORM_VOTE, CAP_GROUP_NON_UNIFORM_VOTE),
        (Self::GROUP_NON_UNIFORM_BALLOT, CAP_GROUP_NON_UNIFORM_BALLOT),
        (
            Self::GROUP_NON_UNIFORM_SHUFFLE,
            CAP_GROUP_NON_UNIFORM_SHUFFLE,
        ),
        (
            Self::GROUP_NON_UNIFORM_SHUFFLE_RELATIVE,
            CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE,
        ),
        (Self::TESSELLATION, CAP_TESSELLATION),
        (Self::SAMPLE_RATE_SHADING, CAP_SAMPLE_RATE_SHADING),
        (Self::SAMPLED_BUFFER, CAP_SAMPLED_BUFFER),
        (
            Self::DEMOTE_TO_HELPER_INVOCATION,
            CAP_DEMOTE_TO_HELPER_INVOCATION,
        ),
        (Self::SHADER_NON_UNIFORM, CAP_SHADER_NON_UNIFORM),
        (
            Self::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
            CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
        ),
        (Self::FLOAT16, CAP_FLOAT16),
        (Self::DRAW_PARAMETERS, CAP_DRAW_PARAMETERS),
        (Self::DENORM_FLUSH_TO_ZERO, CAP_DENORM_FLUSH_TO_ZERO),
        (Self::TRANSFORM_FEEDBACK, CAP_TRANSFORM_FEEDBACK),
        (Self::MESH_SHADING_EXT, CAP_MESH_SHADING_EXT),
        (
            Self::STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
            CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
        ),
        (Self::DERIVATIVE_CONTROL, CAP_DERIVATIVE_CONTROL),
    ];

    #[must_use]
    pub(super) const fn new() -> Self {
        Self(Self::SHADER)
    }

    pub(super) fn enable(&mut self, bit: u64) {
        self.0 |= bit;
    }

    #[must_use]
    pub(super) const fn contains(self, bit: u64) -> bool {
        (self.0 & bit) != 0
    }

    pub(super) fn emit_into(self, out: &mut Vec<u32>) {
        for (bit, cap_word) in Self::ORDERED_CAPS {
            if self.contains(bit) {
                push_op(out, OP_CAPABILITY, &[cap_word]);
            }
        }
    }
}

/// Structural key for lazily interned SPIR-V composite, integer, image, and pointer types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum SpvTypeKey {
    Int {
        width: u32,
        signed: bool,
    },
    Float {
        width: u32,
    },
    Vector {
        elem: u32,
        count: u32,
    },
    Pointer {
        storage: u32,
        pointee: u32,
    },
    StructPair {
        first: u32,
        second: u32,
    },
    Image {
        sampled_ty: u32,
        dim: u32,
        arrayed: bool,
        ms: bool,
    },
    StorageImage {
        sampled_ty: u32,
        dim: u32,
        arrayed: bool,
        format: u32,
    },
    SampledImage {
        image_ty: u32,
    },
    Sampler,
    Array {
        elem: u32,
        len_const: u32,
    },
    RuntimeArray {
        elem: u32,
    },
}

/// Emits the SPIR-V `OpType*` instruction for `key` with result ID `id`.
pub(super) fn emit_type_op(key: SpvTypeKey, id: u32, out: &mut Vec<u32>) {
    match key {
        SpvTypeKey::Int { width, signed } => {
            push_op(out, OP_TYPE_INT, &[id, width, u32::from(signed)]);
        }
        SpvTypeKey::Float { width } => {
            push_op(out, OP_TYPE_FLOAT, &[id, width]);
        }
        SpvTypeKey::Vector { elem, count } => {
            push_op(out, OP_TYPE_VECTOR, &[id, elem, count]);
        }
        SpvTypeKey::Pointer { storage, pointee } => {
            push_op(out, OP_TYPE_POINTER, &[id, storage, pointee]);
        }
        SpvTypeKey::StructPair { first, second } => {
            push_op(out, OP_TYPE_STRUCT, &[id, first, second]);
        }
        SpvTypeKey::Image {
            sampled_ty,
            dim,
            arrayed,
            ms,
        } => {
            // OpTypeImage: SampledType, Dim, Depth=0, Arrayed, MS, Sampled=1, Format=Unknown(0)
            push_op(
                out,
                OP_TYPE_IMAGE,
                &[
                    id,
                    sampled_ty,
                    dim,
                    0,
                    u32::from(arrayed),
                    u32::from(ms),
                    1,
                    0,
                ],
            );
        }
        SpvTypeKey::StorageImage {
            sampled_ty,
            dim,
            arrayed,
            format,
        } => {
            push_op(
                out,
                OP_TYPE_IMAGE,
                &[id, sampled_ty, dim, 0, u32::from(arrayed), 0, 2, format],
            );
        }
        SpvTypeKey::SampledImage { image_ty } => {
            push_op(out, OP_TYPE_SAMPLED_IMAGE, &[id, image_ty]);
        }
        SpvTypeKey::Sampler => {
            push_op(out, OP_TYPE_SAMPLER, &[id]);
        }
        SpvTypeKey::Array { elem, len_const } => {
            push_op(out, OP_TYPE_ARRAY, &[id, elem, len_const]);
        }
        SpvTypeKey::RuntimeArray { elem } => {
            push_op(out, OP_TYPE_RUNTIME_ARRAY, &[id, elem]);
        }
    }
}

/// Insertion-order SPIR-V type arena with O(1) `HashMap` lookup (never iterated).
pub(super) struct SpvTypeInterner<S = RandomState> {
    arena: Vec<(SpvTypeKey, u32)>,
    index: HashMap<SpvTypeKey, u32, S>,
}

impl SpvTypeInterner<RandomState> {
    #[must_use]
    pub(super) fn new() -> Self {
        Self::with_hasher(RandomState::new())
    }
}

impl<S: BuildHasher> SpvTypeInterner<S> {
    #[must_use]
    pub(super) fn with_hasher(hasher: S) -> Self {
        Self {
            arena: Vec::new(),
            index: HashMap::with_hasher(hasher),
        }
    }

    #[must_use]
    pub(super) fn get(&self, key: SpvTypeKey) -> Option<u32> {
        self.index.get(&key).copied()
    }

    pub(super) fn insert(&mut self, key: SpvTypeKey, id: u32) {
        debug_assert!(
            !self.index.contains_key(&key),
            "duplicate SpvTypeKey inserted into SpvTypeInterner"
        );
        self.arena.push((key, id));
        self.index.insert(key, id);
    }

    #[cfg(test)]
    #[must_use]
    pub(super) fn entries(&self) -> &[(SpvTypeKey, u32)] {
        &self.arena
    }
}

#[cfg(test)]
mod tests {
    use std::hash::{BuildHasher, Hasher};

    use super::*;
    use crate::backend::spirv::ops::{STORAGE_FUNCTION, STORAGE_INPUT, STORAGE_OUTPUT};

    #[derive(Clone, Copy)]
    struct SeededXorHasher(u64);

    impl Hasher for SeededXorHasher {
        fn finish(&self) -> u64 {
            self.0
        }

        fn write(&mut self, bytes: &[u8]) {
            for &b in bytes {
                self.0 = self.0.wrapping_mul(0x100_0000_01B3) ^ u64::from(b);
            }
        }
    }

    #[derive(Clone, Copy)]
    struct SeededBuildHasher(u64);

    impl BuildHasher for SeededBuildHasher {
        type Hasher = SeededXorHasher;

        fn build_hasher(&self) -> Self::Hasher {
            SeededXorHasher(self.0)
        }
    }

    #[test]
    fn capabilities_emit_in_fixed_bit_order_regardless_of_enable_order() {
        let base = SpvCapabilities::new();
        assert!(base.contains(SpvCapabilities::SHADER));
        assert!(!base.contains(SpvCapabilities::GROUP_NON_UNIFORM));
        assert!(!base.contains(SpvCapabilities::IMAGE_QUERY));
        let mut base_words = Vec::new();
        base.emit_into(&mut base_words);
        assert_eq!(
            base_words,
            vec![(2 << 16) | u32::from(OP_CAPABILITY), CAP_SHADER]
        );

        let mut only_iq = SpvCapabilities::new();
        only_iq.enable(SpvCapabilities::IMAGE_QUERY);
        assert!(!only_iq.contains(SpvCapabilities::GROUP_NON_UNIFORM));
        assert!(only_iq.contains(SpvCapabilities::IMAGE_QUERY));

        let mut caps_a = SpvCapabilities::new();
        caps_a.enable(SpvCapabilities::IMAGE_QUERY);
        caps_a.enable(SpvCapabilities::GROUP_NON_UNIFORM);
        caps_a.enable(SpvCapabilities::ATOMIC_FLOAT32_ADD_EXT);

        let mut caps_b = SpvCapabilities::new();
        caps_b.enable(SpvCapabilities::ATOMIC_FLOAT32_ADD_EXT);
        caps_b.enable(SpvCapabilities::GROUP_NON_UNIFORM);
        caps_b.enable(SpvCapabilities::IMAGE_QUERY);

        let mut words_a = Vec::new();
        let mut words_b = Vec::new();
        caps_a.emit_into(&mut words_a);
        caps_b.emit_into(&mut words_b);
        assert_eq!(words_a, words_b);
        assert_eq!(
            words_a,
            vec![
                (2 << 16) | u32::from(OP_CAPABILITY),
                CAP_SHADER,
                (2 << 16) | u32::from(OP_CAPABILITY),
                CAP_GROUP_NON_UNIFORM,
                (2 << 16) | u32::from(OP_CAPABILITY),
                CAP_IMAGE_QUERY,
                (2 << 16) | u32::from(OP_CAPABILITY),
                CAP_ATOMIC_FLOAT32_ADD_EXT,
            ]
        );
    }

    #[test]
    fn type_interner_produces_byte_identical_ops_across_distinct_hashers() {
        let keys = [
            SpvTypeKey::Int {
                width: 32,
                signed: true,
            },
            SpvTypeKey::Vector { elem: 10, count: 4 },
            SpvTypeKey::Pointer {
                storage: STORAGE_INPUT,
                pointee: 11,
            },
            SpvTypeKey::StructPair {
                first: 4,
                second: 4,
            },
            SpvTypeKey::Image {
                sampled_ty: 5,
                dim: 1,
                arrayed: false,
                ms: false,
            },
            SpvTypeKey::SampledImage { image_ty: 14 },
            SpvTypeKey::Pointer {
                storage: STORAGE_OUTPUT,
                pointee: 11,
            },
            SpvTypeKey::Pointer {
                storage: STORAGE_FUNCTION,
                pointee: 4,
            },
            // Duplicate lookup must return cached ID without re-emitting.
            SpvTypeKey::Vector { elem: 10, count: 4 },
        ];

        let run = |seed: u64| {
            let mut interner = SpvTypeInterner::with_hasher(SeededBuildHasher(seed));
            let mut next_id = 100u32;
            let mut out = Vec::new();
            let mut ids = Vec::new();
            for key in keys {
                let id = if let Some(existing) = interner.get(key) {
                    existing
                } else {
                    let id = next_id;
                    next_id += 1;
                    emit_type_op(key, id, &mut out);
                    interner.insert(key, id);
                    id
                };
                ids.push(id);
            }
            (ids, out, interner.entries().to_vec())
        };

        let (ids_a, out_a, entries_a) = run(0x1111_2222_3333_4444);
        let (ids_b, out_b, entries_b) = run(0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(ids_a, ids_b);
        assert_eq!(out_a, out_b);
        assert_eq!(entries_a, entries_b);
        assert_eq!(entries_a.len(), 8);
        assert_eq!(ids_a[1], ids_a[8]);

        // Verify W22C capability bit constants are distinct and emitted in fixed order.
        let mut w22c_caps = SpvCapabilities::new();
        w22c_caps.enable(SpvCapabilities::IMAGE_GATHER_EXTENDED);
        w22c_caps.enable(SpvCapabilities::SAMPLED_CUBE_ARRAY);
        w22c_caps.enable(SpvCapabilities::SAMPLED_1D);
        let mut cap_words = Vec::new();
        w22c_caps.emit_into(&mut cap_words);
        assert_eq!(
            cap_words,
            vec![
                (2 << 16) | 0x0011,
                CAP_SHADER,
                (2 << 16) | 0x0011,
                CAP_SAMPLED_1D,
                (2 << 16) | 0x0011,
                CAP_SAMPLED_CUBE_ARRAY,
                (2 << 16) | 0x0011,
                CAP_IMAGE_GATHER_EXTENDED,
            ]
        );
    }
}
