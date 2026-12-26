// Modified for the larp integration of codingkoala/bink2-decoder.
//! Clean-room Bink 2 (`.bk2`) video and audio decoder.
//!
//! - [`container`]: file header, audio track table, frame index and frame packets.
//! - [`AudioDecoder`]: Bink Audio (DCT codec, mono or stereo, versions 1 and 2) to interleaved
//!   16-bit PCM; [`decode_track`] decodes a whole track. The RDFT codec is not supported.
//! - [`Decoder`]: video decoding to planar 8-bit YUV 4:2:0 (+ optional alpha) for both the
//!   float variant (revisions `a`, `d`, `f`) and the integer variant (`g` and later).
//!
//! ```ignore
//! let data = std::fs::read("movie.bk2")?;
//! let file = bink2::Container::parse(&data)?;
//! let mut dec = bink2::Decoder::new(&file.header)?;
//! for i in 0..file.num_frames() {
//!     let pkt = file.frame(i)?;
//!     let frame = dec.decode(pkt.video, pkt.keyframe)?;
//!     println!("{}x{} y[0] = {}", frame.width, frame.height, frame.y[0]);
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![allow(dead_code, unused_imports)] // Keep the upstream API available for Stage 2 audio.

pub mod audio;
pub mod bits;
pub mod container;
mod dsp;
pub mod edge_flags;
mod error;
mod f;
mod frame;
mod g;
mod loop_filter;
mod par;
#[allow(missing_docs)]
#[rustfmt::skip]
pub mod tables;
mod video;
pub mod vlc;

pub use audio::{AudioDecoder, decode_track};
pub use container::{AudioTrack, Container, FrameEntry, FramePacket, Header};
pub use error::{Error, Result};
pub use frame::{MARGIN, VideoFrame};
pub(super) fn shutdown() {
    par::shutdown();
}
pub use video::{
    Decoder, DecoderOptions, MbInfo, OutOfRangeMv, PlaneRows, SliceFailure, SliceReport, slice_boundaries,
};

#[cfg(test)]
mod e2e_tests;
