//! Guest video session contract (`docs/tasks/video-pipeline.md`): codec selection, image pool
//! layout, bounded input, the image/fence protocol of a native video decoder, EOS/Flush/Stop,
//! and writing decoded pictures in the pools' storage formats. Decoding itself is behind
//! [`backend::VideoBackend`], implemented by the app over `viberden-video-dec`.
#![forbid(unsafe_code)]

pub mod backend;
pub mod codec;
pub mod convert;
pub mod host1x;
pub mod input_queue;
pub mod layout;
pub mod session;

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "small fixture dimensions and counters"
)]
mod tests;
