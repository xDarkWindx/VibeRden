//! Buffer textures kept on the device between draws.
//!
//! Games keep skinning and instance data in them and bind the same few for thousands of draws, so a
//! buffer is uploaded once for each content the guest gave it.

use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use super::Res;
use super::ssbos::ResidentSsboBuffers;
use crate::cache_budget::{CacheBudget, collect_lru};
use crate::context_probe::vk_err;
use crate::kepler_compute_sink::{HOST_VISIBLE_COHERENT, TransientTexelBuffer};
use crate::resident_surfaces::FxHashMap;
use crate::resources::dev_handles;
use crate::{VkBackendError as E, VkHeadlessContext};

/// Content that was not used since is collected past this size.
const BUDGET: CacheBudget = CacheBudget {
    expected: 256 << 20,
    minimum: 192 << 20,
};
/// The buffers used last are never collected: the command being recorded may name any of them. No
/// pipeline has this many bindings.
const PINNED_USES: u64 = 512;

/// What the buffers did since the session began.
#[derive(Debug, Default)]
pub(crate) struct TexelBufferCounts {
    reused: AtomicU64,
    uploaded: AtomicU64,
    uploaded_bytes: AtomicU64,
}

impl TexelBufferCounts {
    /// `(bindings served by a kept buffer, uploads, bytes uploaded)`.
    pub(crate) fn get(&self) -> (u64, u64, u64) {
        (
            self.reused.load(Ordering::Relaxed),
            self.uploaded.load(Ordering::Relaxed),
            self.uploaded_bytes.load(Ordering::Relaxed),
        )
    }

    fn count_upload(&self, bytes: usize) {
        self.uploaded.fetch_add(1, Ordering::Relaxed);
        self.uploaded_bytes
            .fetch_add(u64::try_from(bytes).unwrap_or(u64::MAX), Ordering::Relaxed);
    }
}

/// One view of one content. The length is part of it because a descriptor can show less of a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    content_id: u64,
    format: vk::Format,
    len: usize,
}

struct Kept {
    buffer: TransientTexelBuffer,
    last_used: u64,
}

/// A buffer texture as a draw or dispatch binds it.
pub(super) struct TexelBufferUse<'a> {
    pub(super) binding: u32,
    pub(super) format: vk::Format,
    pub(super) texels: &'a [u8],
    /// Texel count of a buffer that the shader only asks the size of.
    pub(super) only_width: Option<u32>,
    /// Identity of `texels`; zero where nobody watches the memory they came from.
    pub(super) content_id: u64,
}

#[derive(Default)]
pub(super) struct ResidentTexelBuffers {
    kept: FxHashMap<Key, Kept>,
    bytes: u64,
    uses: u64,
}

impl ResidentTexelBuffers {
    pub(super) const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// View of the buffer that `wanted` describes, uploaded if no earlier draw left it here.
    ///
    /// `retired` receives what the commands recorded up to now may still read: it must live until
    /// they have completed.
    pub(super) fn view(
        &mut self,
        ctx: &VkHeadlessContext,
        wanted: &TexelBufferUse<'_>,
        counts: &TexelBufferCounts,
        retired: &mut Vec<TransientTexelBuffer>,
    ) -> Res<vk::BufferView> {
        self.uses = self.uses.saturating_add(1);
        let key = Key {
            content_id: wanted.content_id,
            format: wanted.format,
            len: wanted.texels.len(),
        };
        let watched = wanted.content_id != 0 && !wanted.texels.is_empty();
        if watched && let Some(kept) = self.kept.get_mut(&key) {
            kept.last_used = self.uses;
            counts.reused.fetch_add(1, Ordering::Relaxed);
            return Ok(kept.buffer.view);
        }
        let buffer = TransientTexelBuffer::create_uniform(
            ctx,
            wanted.binding,
            wanted.format,
            wanted.texels,
            wanted.only_width,
        )?;
        counts.count_upload(wanted.texels.len());
        let view = buffer.view;
        if watched {
            self.collect(byte_len(&buffer), retired);
            self.bytes = self.bytes.saturating_add(byte_len(&buffer));
            self.kept.insert(
                key,
                Kept {
                    buffer,
                    last_used: self.uses,
                },
            );
        } else {
            retired.push(buffer);
        }
        Ok(view)
    }

    fn collect(&mut self, incoming: u64, retired: &mut Vec<TransientTexelBuffer>) {
        if !BUDGET.needs_collection(self.bytes, incoming) {
            return;
        }
        let pinned_from = self.uses.saturating_sub(PINNED_USES);
        let victims = collect_lru(
            BUDGET,
            self.bytes,
            incoming,
            self.kept
                .iter()
                .filter(|(_, kept)| kept.last_used < pinned_from)
                .map(|(key, kept)| (*key, kept.last_used, byte_len(&kept.buffer))),
        );
        for key in victims {
            self.retire(&key, retired);
        }
    }

    /// Lets go of contents that the guest has overwritten or the texture cache dropped.
    pub(super) fn forget(
        &mut self,
        is_gone: impl Fn(u64) -> bool,
        retired: &mut Vec<TransientTexelBuffer>,
    ) {
        let gone: Vec<Key> = self
            .kept
            .keys()
            .filter(|key| is_gone(key.content_id))
            .copied()
            .collect();
        for key in gone {
            self.retire(&key, retired);
        }
    }

    fn retire(&mut self, key: &Key, retired: &mut Vec<TransientTexelBuffer>) {
        if let Some(kept) = self.kept.remove(key) {
            self.bytes = self.bytes.saturating_sub(byte_len(&kept.buffer));
            retired.push(kept.buffer);
        }
    }

    /// The device must be idle.
    pub(super) fn destroy(&mut self, ctx: &VkHeadlessContext) {
        for (_, kept) in self.kept.drain() {
            kept.buffer.destroy(ctx);
        }
        self.bytes = 0;
    }
}

/// Where the texels of a buffer texture are that the GPU wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TexelWindow {
    pub(crate) content_id: u64,
    pub(crate) offset: u64,
    pub(crate) len: u64,
}

impl TexelWindow {
    /// A view of them, which the caller destroys.
    pub(super) fn view(
        self,
        ctx: &VkHeadlessContext,
        buffers: &mut ResidentSsboBuffers,
        format: vk::Format,
    ) -> Res<vk::BufferView> {
        let end = (self.offset.checked_add(self.len))
            .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
        let buffer = buffers
            .buffer_range_by_content_id(
                ctx,
                self.content_id,
                self.offset,
                end,
                HOST_VISIBLE_COHERENT,
            )?
            .ok_or(E::RecorderStateViolation("missing_resident_compute_ssbo"))?;
        view_of_texels(ctx, buffer, format, (self.offset, self.len))
    }
}

/// A view of the texels in `len` bytes of `buffer` from `offset` on.
pub(super) fn view_of_texels(
    ctx: &VkHeadlessContext,
    buffer: vk::Buffer,
    format: vk::Format,
    (offset, len): (u64, u64),
) -> Res<vk::BufferView> {
    let (_, dev) = dev_handles(ctx)?;
    let info = vk::BufferViewCreateInfo::default()
        .buffer(buffer)
        .format(format)
        .offset(offset)
        .range(len);
    // SAFETY: `buffer` belongs to `dev` and holds the range, which the caller aligned.
    unsafe { dev.create_buffer_view(&info, None) }.map_err(|e| vk_err("vkCreateBufferView", e))
}

fn byte_len(buffer: &TransientTexelBuffer) -> u64 {
    u64::try_from(buffer.byte_len).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use super::{BUDGET, PINNED_USES, ResidentTexelBuffers, TexelBufferCounts, TexelBufferUse};
    use crate::kepler_compute_sink::TransientTexelBuffer;
    use crate::{VkHeadlessConfig, VkHeadlessContext};

    const FORMAT: vk::Format = vk::Format::R32G32B32A32_SFLOAT;

    fn context() -> VkHeadlessContext {
        VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            ..VkHeadlessConfig::default()
        })
        .unwrap()
    }

    #[test]
    fn a_buffer_is_uploaded_once_for_each_content() {
        let ctx = context();
        let mut buffers = ResidentTexelBuffers::default();
        let counts = TexelBufferCounts::default();
        let mut retired: Vec<TransientTexelBuffer> = Vec::new();
        let texels = [7u8; 64];
        let mut bind = |content_id: u64, texels: &[u8], retired: &mut Vec<_>| {
            let wanted = TexelBufferUse {
                binding: 3,
                format: FORMAT,
                texels,
                only_width: None,
                content_id,
            };
            buffers.view(&ctx, &wanted, &counts, retired).unwrap()
        };
        let first = bind(1, &texels, &mut retired);
        assert_eq!(bind(1, &texels, &mut retired), first);
        // Another content, or less of the same one, is another view.
        assert_ne!(bind(2, &texels, &mut retired), first);
        assert_ne!(bind(1, &texels[..32], &mut retired), first);
        assert_eq!(counts.get(), (1, 3, 64 + 64 + 32));
        assert!(retired.is_empty());
        // Nobody watches this memory: the bytes may differ next time.
        bind(0, &texels, &mut retired);
        bind(0, &texels, &mut retired);
        assert_eq!((counts.get().0, retired.len()), (1, 2));

        // The device may still read what was let go: the caller decides when it dies.
        buffers.forget(|content_id| content_id == 1, &mut retired);
        assert_eq!((retired.len(), buffers.kept.len()), (4, 1));
        assert_eq!(buffers.bytes, 64);
        for buffer in retired {
            buffer.destroy(&ctx);
        }
        buffers.destroy(&ctx);
        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }

    #[test]
    fn old_contents_leave_when_the_budget_is_spent_and_recent_ones_stay() {
        let ctx = context();
        let mut buffers = ResidentTexelBuffers::default();
        let counts = TexelBufferCounts::default();
        let mut retired: Vec<TransientTexelBuffer> = Vec::new();
        // The smallest buffer of a device is far below this one, so the budget is spent by count.
        let texels = vec![0u8; 48 << 20];
        let mut bind = |content_id: u64, retired: &mut Vec<_>| {
            let wanted = TexelBufferUse {
                binding: 0,
                format: FORMAT,
                texels: &texels,
                only_width: None,
                content_id,
            };
            buffers.view(&ctx, &wanted, &counts, retired).unwrap();
        };
        for content_id in 1..=6 {
            bind(content_id, &mut retired);
        }
        // All of them may belong to the command being recorded.
        assert!(retired.is_empty());
        for _ in 0..=PINNED_USES {
            bind(6, &mut retired);
        }
        bind(7, &mut retired);
        assert!(buffers.bytes <= BUDGET.expected);
        let mut kept: Vec<u64> = buffers.kept.keys().map(|key| key.content_id).collect();
        kept.sort_unstable();
        assert_eq!(kept, [4, 5, 6, 7]);
        assert_eq!(retired.len(), 3);
        for buffer in retired {
            buffer.destroy(&ctx);
        }
        buffers.destroy(&ctx);
        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }
}
