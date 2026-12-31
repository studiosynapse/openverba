//! Offline speaker diarization (post-stop post-processing).
//!
//! Additive module added in round 3: it does not touch the live audio
//! pipeline, VAD, transcription workers or existing Tauri contracts/events.
//! See `FORK_NOTES.md` §11 for the runtime decision and verified limits.

pub mod clustering;
pub mod commands;
pub mod engine;
pub mod fbank;
pub mod model_store;
pub mod ort_engine;
pub mod overlap;
pub mod smoke;
pub mod spherevbx;
