//! Offline diarization engine abstraction.
//!
//! Round-4 runtime decision (see FORK_NOTES §12.C): the Rust crate
//! `sherpa-onnx` 2.0.4 (default `static` feature; its `-sys` build script
//! downloads the prebuilt Windows x64 static archive at build time) behind
//! this trait, giving parity with the validated Python spike. The `ort`
//! route remains a fallback only. [`UnavailableEngine`] is kept as a
//! structured-error placeholder and is no longer registered by the command.

use super::overlap::DiarSpan;

/// Default clustering threshold for automatic speaker-count mode.
///
/// Round 3a (short clips): 0.5 fragments speakers, 0.7 gave exact counts.
/// Round 11 (long realistic bench `long6`, 792 s, 6 voices, channel
/// variation + opus + overlap, see FORK_NOTES §18): sweep 0.5/0.65/0.8/
/// 0.85/0.9/0.95/1.1 on the sherpa path gave detected counts
/// 30/13/9/9/8/6/4 with DER 12.0/11.5/12.2/12.2/12.2/21.6/38.9 %. No
/// threshold reaches 6±1 without a large DER loss (forced-6 HAC merges
/// wrong pairs). 0.9 is the measured compromise: count 13→8 vs 0.65 at
/// +0.7 pt DER, and short scenarios B/C/E are unchanged at 0.9 (exact
/// counts, identical DER). The UI still exposes the threshold as a
/// preset and an explicit speaker count, which is the reliable control.
pub const DEFAULT_CLUSTER_THRESHOLD: f32 = 0.9;

/// Minimum duration parameters kept in sync with the validated Python spike
/// (`min_duration_on=0.3`, `min_duration_off=0.5`).
pub const MIN_DURATION_ON_SECONDS: f64 = 0.3;
pub const MIN_DURATION_OFF_SECONDS: f64 = 0.5;

/// Clustering engine selection (round 16, additive; default HAC).
/// `SphereVbx` (MS-SphereVBx-PF, round-15 promoted config) is only ever
/// executed by the ort engine; any failure falls back to HAC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusteringEngine {
    Hac,
    SphereVbx,
}

impl ClusteringEngine {
    pub fn from_str(s: Option<&str>) -> Self {
        match s {
            Some("spherevbx") => Self::SphereVbx,
            _ => Self::Hac,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            ClusteringEngine::Hac => "hac",
            ClusteringEngine::SphereVbx => "spherevbx",
        }
    }
}

#[derive(Debug, Clone)]
pub struct DiarizeOptions {
    /// Force the number of speakers; `None` = estimate automatically.
    pub num_speakers: Option<u32>,
    pub cluster_threshold: f32,
    /// Clustering path (additive, round 16; default HAC).
    pub clustering_engine: ClusteringEngine,
}

impl Default for DiarizeOptions {
    fn default() -> Self {
        Self {
            num_speakers: None,
            cluster_threshold: DEFAULT_CLUSTER_THRESHOLD,
            clustering_engine: ClusteringEngine::Hac,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DiarizationError {
    pub code: String,
    pub message: String,
}

impl DiarizationError {
    pub fn engine_unavailable() -> Self {
        Self {
            code: "engine_unavailable".to_string(),
            message: "Speaker recognition is not available in this build yet. \
                      The recording and transcript were not modified."
                .to_string(),
        }
    }

    pub fn to_json_string(&self) -> String {
        serde_json::json!({ "code": self.code, "message": self.message }).to_string()
    }
}

/// Whether the sherpa-onnx shared library in use actually has GPU execution
/// providers compiled in. Evidence (round 5 Gate A probe on sherpa-onnx
/// 2.0.4 `win-x64-shared-MT-Release`): `vulkan` -> "Unsupported string …
/// Fallback to cpu", `directml` -> EP not compiled, `cuda` -> "Available
/// providers: CPUExecutionProvider … Fallback to cpu!". Flip to true only
/// after re-running the probe against a GPU-enabled library build.
pub const SHERPA_GPU_EP_COMPILED: bool = false;

/// Whether the `ort` crate was built with its DirectML execution provider
/// (Windows x86_64 target dependency enables ort's `directml` feature in
/// Cargo.toml). Runtime acceptance is still probed per run: if creating a
/// DirectML session fails, the command chain falls back and reports CPU.
pub const ORT_DML_COMPILED: bool = cfg!(all(target_os = "windows", target_arch = "x86_64"));

/// User preference for the diarization execution provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderPreference {
    Auto,
    Cpu,
    Gpu,
}

impl ProviderPreference {
    pub fn from_str(s: Option<&str>) -> Self {
        match s {
            Some("cpu") => Self::Cpu,
            Some("gpu") => Self::Gpu,
            _ => Self::Auto,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            ProviderPreference::Auto => "auto",
            ProviderPreference::Cpu => "cpu",
            ProviderPreference::Gpu => "gpu",
        }
    }
}

/// Candidate provider chain for a preference, in attempt order. GPU-capable
/// entries are only included when the library actually compiled them in
/// (`SHERPA_GPU_EP_COMPILED`); otherwise the honest effective provider is CPU
/// (sherpa would silently fall back internally anyway — see Gate A probe).
pub fn provider_candidates(preference: ProviderPreference) -> Vec<&'static str> {
    match preference {
        ProviderPreference::Cpu => vec!["cpu"],
        _ => {
            let mut v: Vec<&'static str> = Vec::new();
            if SHERPA_GPU_EP_COMPILED {
                #[cfg(target_os = "windows")]
                v.extend(["vulkan", "directml", "cuda"]);
                #[cfg(target_os = "macos")]
                v.extend(["coreml"]);
                #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
                v.extend(["vulkan", "cuda"]);
            }
            v.push("cpu");
            v
        }
    }
}

/// Engine output: diarization spans plus the provider actually used.
#[derive(Debug, Clone)]
pub struct DiarizationOutcome {
    pub spans: Vec<DiarSpan>,
    /// Effective compute provider ("cpu" while GPU EPs are not compiled in).
    pub provider_used: String,
    /// First candidate accepted by the sherpa layer (may differ from effective).
    pub provider_requested: String,
    /// True only when a GPU EP really ran (see `SHERPA_GPU_EP_COMPILED`).
    pub gpu_effective: bool,
    /// Clustering actually used: "hac" | "spherevbx-ms" | "hac-fallback"
    /// (additive, round 16).
    pub clustering_used: String,
}

/// Synchronous offline engine trait. Implementations run on a blocking task
/// (post-stop, never in an audio callback) over 16 kHz mono samples.
pub trait DiarizationEngine: Send + Sync {
    fn diarize(
        &self,
        samples_16k_mono: &[f32],
        options: &DiarizeOptions,
    ) -> Result<DiarizationOutcome, DiarizationError>;
}

fn engine_error(message: String) -> DiarizationError {
    DiarizationError {
        code: "engine_error".to_string(),
        message,
    }
}

/// Production engine based on the `sherpa-onnx` Rust crate
/// (`OfflineSpeakerDiarization`): pyannote segmentation + speaker embedding
/// + FastClustering, identical pipeline to the Python spike (sherpa-onnx 2.0.4).
pub struct SherpaEngine {
    segmentation_model: std::path::PathBuf,
    embedding_model: std::path::PathBuf,
}

impl SherpaEngine {
    pub fn new(
        segmentation_model: std::path::PathBuf,
        embedding_model: std::path::PathBuf,
    ) -> Self {
        Self {
            segmentation_model,
            embedding_model,
        }
    }
}

impl SherpaEngine {
    fn run_with_provider(
        &self,
        samples_16k_mono: &[f32],
        options: &DiarizeOptions,
        provider: &str,
    ) -> Result<Vec<DiarSpan>, DiarizationError> {
        use sherpa_onnx::{
            FastClusteringConfig, OfflineSpeakerDiarization, OfflineSpeakerDiarizationConfig,
            OfflineSpeakerSegmentationModelConfig, OfflineSpeakerSegmentationPyannoteModelConfig,
            SpeakerEmbeddingExtractorConfig,
        };

        let config = OfflineSpeakerDiarizationConfig {
            segmentation: OfflineSpeakerSegmentationModelConfig {
                pyannote: OfflineSpeakerSegmentationPyannoteModelConfig {
                    model: Some(self.segmentation_model.to_string_lossy().into_owned()),
                    // Same ratio as the upstream Rust example and the Python spike defaults.
                    window_shift_ratio: 0.1,
                },
                provider: Some(provider.to_string()),
                ..Default::default()
            },
            embedding: SpeakerEmbeddingExtractorConfig {
                model: Some(self.embedding_model.to_string_lossy().into_owned()),
                provider: Some(provider.to_string()),
                ..Default::default()
            },
            clustering: FastClusteringConfig {
                // sherpa convention: -1 = estimate the number of speakers.
                num_clusters: options
                    .num_speakers
                    .map(|n| n as i32)
                    .unwrap_or(-1),
                threshold: options.cluster_threshold,
                compute_confidence: false,
            },
            ..Default::default()
        };

        // NOTE: sherpa-onnx 2.0.4 `create`/`process_with_callback` return Option.
        let diarizer = OfflineSpeakerDiarization::create(&config).ok_or_else(|| {
            engine_error(format!(
                "Could not initialize speaker recognition with provider '{}'.",
                provider
            ))
        })?;

        let result = diarizer
            .process_with_callback(samples_16k_mono, |_, _| {})
            .ok_or_else(|| {
                engine_error(format!(
                    "Speaker recognition failed with provider '{}' (empty result).",
                    provider
                ))
            })?;

        let mut spans: Vec<DiarSpan> = result
            .sort_by_start_time()
            .into_iter()
            .filter(|s| s.speaker >= 0 && s.end > s.start)
            .map(|s| DiarSpan {
                start: s.start as f64,
                end: s.end as f64,
                speaker_id: s.speaker as u32,
            })
            .collect();
        spans.sort_by(|a, b| {
            a.start
                .partial_cmp(&b.start)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Ok(spans)
    }
}

impl DiarizationEngine for SherpaEngine {
    fn diarize(
        &self,
        samples_16k_mono: &[f32],
        options: &DiarizeOptions,
    ) -> Result<DiarizationOutcome, DiarizationError> {
        self.diarize_with_preference(samples_16k_mono, options, ProviderPreference::Auto)
    }
}

impl SherpaEngine {
    /// Tries the provider chain for `preference` in order; the first candidate
    /// whose create+process succeed wins. On total failure returns the last
    /// error (caller must leave the DB untouched).
    pub fn diarize_with_preference(
        &self,
        samples_16k_mono: &[f32],
        options: &DiarizeOptions,
        preference: ProviderPreference,
    ) -> Result<DiarizationOutcome, DiarizationError> {
        let candidates = provider_candidates(preference);
        let mut last_error: Option<DiarizationError> = None;
        for candidate in &candidates {
            match self.run_with_provider(samples_16k_mono, options, candidate) {
                Ok(spans) => {
                    let gpu_effective =
                        SHERPA_GPU_EP_COMPILED && *candidate != "cpu";
                    // Distinct label for the sherpa path in provider chains (round 6).
                    let provider_used = if gpu_effective {
                        candidate.to_string()
                    } else {
                        "cpu-sherpa".to_string()
                    };
                    log::info!(
                        "diarization provider preference={} requested={} effective={} gpu_effective={}",
                        preference.as_str(),
                        candidate,
                        provider_used,
                        gpu_effective
                    );
                    return Ok(DiarizationOutcome {
                        spans,
                        provider_used,
                        provider_requested: candidate.to_string(),
                        gpu_effective,
                        // sherpa clustering is internal and always HAC-family.
                        clustering_used: "hac".to_string(),
                    });
                }
                Err(e) => {
                    log::warn!(
                        "diarization provider '{}' failed ({}), trying next candidate",
                        candidate,
                        e.message
                    );
                    last_error = Some(e);
                }
            }
        }
        Err(last_error.unwrap_or_else(|| {
            engine_error("No diarization provider candidate succeeded.".to_string())
        }))
    }
}

/// Placeholder engine kept for structured-error compatibility; the command
/// registers [`SherpaEngine`] since round 4.
pub struct UnavailableEngine;

impl DiarizationEngine for UnavailableEngine {
    fn diarize(
        &self,
        _samples_16k_mono: &[f32],
        _options: &DiarizeOptions,
    ) -> Result<DiarizationOutcome, DiarizationError> {
        Err(DiarizationError::engine_unavailable())
    }
}
