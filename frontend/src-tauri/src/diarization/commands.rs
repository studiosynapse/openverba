//! Tauri command: offline diarization post-processing for a finished meeting.
//!
//! Additive only: reads the final mixed recording + saved transcript segments,
//! decodes/resamples with the existing decoder utilities (16 kHz mono), runs
//! the diarization engine OFF the audio callback (this is a command task),
//! assigns speakers by maximum overlap and persists them in the `speaker`
//! column. The live pipeline, VAD, workers and existing events are untouched.

use super::engine::{
    DiarizationEngine, DiarizationOutcome, DiarizeOptions, ProviderPreference, SherpaEngine,
    ORT_DML_COMPILED,
};
use super::ort_engine::{OrtEngine, OrtMode};
use super::model_store;
use super::overlap::{assign_all, TranscriptSpan};
use crate::audio::decoder::decode_audio_file;
use crate::audio::retranscription::find_audio_file;
use crate::database::repositories::meeting::MeetingsRepository;
use crate::database::repositories::transcript::TranscriptsRepository;
use crate::state::AppState;
use serde::Serialize;
use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Instant;
use tauri::{AppHandle, Manager, Runtime, State};

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DiarizeMeetingResult {
    pub speakers_detected: u64,
    pub segments_updated: u64,
    pub elapsed_ms: u64,
    /// Effective compute provider of the successful run (additive, round 5).
    pub provider_used: String,
    /// First accepted candidate from the provider chain (additive, round 5).
    pub provider_requested: String,
    /// True only when a GPU execution provider really ran (additive, round 5).
    pub gpu_effective: bool,
    /// Clustering actually used: "hac" | "spherevbx-ms" | "hac-fallback"
    /// (additive, round 16).
    pub clustering_used: String,
}

fn structured_error(code: &str, message: &str) -> String {
    serde_json::json!({ "code": code, "message": message }).to_string()
}

/// SHA-256 of sherpa-compatible `onnxruntime.dll` builds (round 9: also the
/// master-sourced build, ORT 1.32.0, hash measured on the pinned build):
/// the sherpa engine is only attempted when the shipped DLL matches one of
/// these builds. With any other ORT dll (e.g. 1.22 required by the `ort`
/// crate / Parakeet) sherpa session creation crashes the process (access
/// violation, round 6/7 evidence) instead of failing cleanly — see
/// FORK_NOTES §15/§16.
const ORT_SHERPA_DLL_SHA256: [&str; 2] = [
    "7f66f939a881baf4f46a2216496798edf4a1429878b646d12674aa62f27d8a25", // prebuilt 2.0.4 (ORT 1.28.2)
    "666b00c59f04d0e21a9f6258f12216a4bda07165c5105db377761900d6b39454", // master-pinned build (ORT 1.32.0)
];

pub(crate) fn sherpa_dll_safe<R: Runtime>(app: &AppHandle<R>) -> bool {
    use sha2::{Digest, Sha256};
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(p) = app
        .path()
        .resolve("onnxruntime.dll", tauri::path::BaseDirectory::Resource)
    {
        candidates.push(p);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("onnxruntime.dll"));
        }
    }
    for c in candidates {
        if let Ok(bytes) = std::fs::read(&c) {
            let mut hasher = Sha256::new();
            hasher.update(&bytes);
            let actual = format!("{:x}", hasher.finalize());
            if ORT_SHERPA_DLL_SHA256.iter().any(|h| *h == actual) {
                return true;
            }
        }
    }
    false
}

/// Runs the blocking diarization engines on decoded 16 kHz mono samples,
/// walking the engine chain for the user's preference (round 7, from release
/// RTF measurements: sherpa-CPU 0.09 < ort-DML ≈ ort-CPU 0.15):
/// Auto: Sherpa-CPU first ONLY when the shipped onnxruntime.dll is the
/// pinned sherpa 1.28.2 build (otherwise unsafe — see `sherpa_dll_safe`),
/// then Ort-DirectML (if compiled) -> Ort-CPU;
/// Gpu: Ort-DirectML -> Ort-CPU (-> Sherpa-CPU if safe);
/// Cpu: Ort-CPU (-> Sherpa-CPU if safe).
/// First success wins; DB untouched on failure.
pub(crate) fn run_engine(
    samples: Vec<f32>,
    options: DiarizeOptions,
    preference: ProviderPreference,
    sherpa_safe: bool,
    segmentation_model: PathBuf,
    embedding_model: PathBuf,
) -> Result<DiarizationOutcome, String> {
    let try_ort = |mode: OrtMode| -> Result<DiarizationOutcome, String> {
        let engine = OrtEngine::new(
            segmentation_model.clone(),
            embedding_model.clone(),
            mode,
        );
        engine
            .diarize(&samples, &options)
            .map_err(|e| e.to_json_string())
    };
    let try_sherpa = || -> Result<DiarizationOutcome, String> {
        let engine = SherpaEngine::new(segmentation_model.clone(), embedding_model.clone());
        engine
            .diarize_with_preference(&samples, &options, preference)
            .map_err(|e| e.to_json_string())
    };

    // Fallback tail shared by all branches: sherpa only when DLL-safe.
    let sherpa_tail = |prev: Result<DiarizationOutcome, String>| -> Result<DiarizationOutcome, String> {
        match prev {
            Ok(o) => Ok(o),
            Err(e) => {
                if sherpa_safe {
                    log::warn!("previous engines failed ({}), falling back to sherpa-cpu", e);
                    try_sherpa()
                } else {
                    Err(e)
                }
            }
        }
    };
    // Round 16: explicit spherevbx request forces the ort path (sherpa's
    // clustering is internal and cannot run MS-SphereVBx). Provider
    // preference still applies inside ort; the shared sherpa tail remains
    // only as last-resort fallback if every ort attempt errors entirely
    // (reported honestly via clustering_used="hac").
    if options.clustering_engine == super::engine::ClusteringEngine::SphereVbx {
        return match preference {
            ProviderPreference::Cpu => sherpa_tail(try_ort(OrtMode::Cpu)),
            _ => {
                if ORT_DML_COMPILED {
                    match try_ort(OrtMode::Directml) {
                        Ok(outcome) => return Ok(outcome),
                        Err(e) => log::warn!(
                            "spherevbx ort-directml failed ({}), falling back to ort-cpu",
                            e
                        ),
                    }
                }
                sherpa_tail(try_ort(OrtMode::Cpu))
            }
        };
    }
    match preference {
        ProviderPreference::Cpu => sherpa_tail(try_ort(OrtMode::Cpu)),
        ProviderPreference::Auto => {
            if sherpa_safe {
                match try_sherpa() {
                    Ok(outcome) => return Ok(outcome),
                    Err(e) => log::warn!(
                        "sherpa-cpu diarization failed ({}), falling back to ort engines",
                        e
                    ),
                }
            }
            if ORT_DML_COMPILED {
                match try_ort(OrtMode::Directml) {
                    Ok(outcome) => return Ok(outcome),
                    Err(e) => log::warn!(
                        "ort-directml diarization unavailable ({}), falling back to ort-cpu",
                        e
                    ),
                }
            }
            sherpa_tail(try_ort(OrtMode::Cpu))
        }
        ProviderPreference::Gpu => {
            if ORT_DML_COMPILED {
                match try_ort(OrtMode::Directml) {
                    Ok(outcome) => return Ok(outcome),
                    Err(e) => log::warn!(
                        "ort-directml diarization unavailable ({}), falling back to ort-cpu",
                        e
                    ),
                }
            }
            sherpa_tail(try_ort(OrtMode::Cpu))
        }
    }
}

/// Recognize speakers in a completed meeting recording.
///
/// `numSpeakers` optionally forces the speaker count; `clusterThreshold`
/// defaults to [`super::engine::DEFAULT_CLUSTER_THRESHOLD`] (0.9, round 11).
/// Engine: sherpa-onnx crate (round 4). Any failure before valid spans are
/// produced returns a structured error and modifies nothing in the DB.
#[tauri::command]
pub async fn diarize_meeting<R: Runtime>(
    app: AppHandle<R>,
    state: State<'_, AppState>,
    meeting_id: String,
    num_speakers: Option<u32>,
    cluster_threshold: Option<f32>,
    provider_preference: Option<String>,
    clustering_engine: Option<String>,
) -> Result<DiarizeMeetingResult, String> {
    let started = Instant::now();
    let pool = state.db_manager.pool();

    // 1. Resolve the meeting folder and its final audio file.
    let meeting = MeetingsRepository::get_meeting_metadata(pool, &meeting_id)
        .await
        .map_err(|e| structured_error("db_error", &format!("Could not load the meeting: {}", e)))?
        .ok_or_else(|| structured_error("meeting_not_found", "Meeting not found."))?;
    let folder_path = meeting.folder_path.clone().ok_or_else(|| {
        structured_error(
            "no_audio_folder",
            "This meeting has no recording folder, so speakers cannot be recognized.",
        )
    })?;
    let audio_path = find_audio_file(&PathBuf::from(&folder_path))
        .map_err(|e| structured_error("no_audio_file", &format!("No recording audio found: {}", e)))?;

    // 2. Load transcript segments with timing (paginated repository).
    let (transcripts, _total) =
        MeetingsRepository::get_meeting_transcripts_paginated(pool, &meeting_id, 1_000_000, 0)
            .await
            .map_err(|e| structured_error("db_error", &format!("Could not load the transcript: {}", e)))?;
    let spans: Vec<TranscriptSpan> = transcripts
        .iter()
        .filter_map(|t| match (t.audio_start_time, t.audio_end_time) {
            (Some(start), Some(end)) => Some(TranscriptSpan {
                id: t.id.clone(),
                start,
                end,
            }),
            _ => None,
        })
        .collect();
    if spans.is_empty() {
        return Err(structured_error(
            "no_timed_segments",
            "This meeting has no transcript segments with timestamps to label.",
        ));
    }

    // 3. Ensure pinned models (runtime download + SHA-256 verification).
    //    Weights never ship in the repo/installer (strategy (ii), LICENSE-AUDIT).
    let models_dir = app
        .path()
        .app_data_dir()
        .map(|d| d.join("diarization-models"))
        .map_err(|e| structured_error("models_dir", &format!("Could not resolve the app data folder: {}", e)))?;
    let segmentation_path = model_store::ensure_segmentation_model(&models_dir)
        .await
        .map_err(|e| structured_error("model_download_failed", &e))?;
    let embedding_path = model_store::ensure_embedding_model(&models_dir)
        .await
        .map_err(|e| structured_error("model_download_failed", &e))?;

    // 4. Decode + resample to 16 kHz mono on a blocking task (existing utils).
    let samples_16k = tauri::async_runtime::spawn_blocking(move || {
        let decoded = decode_audio_file(&audio_path)?;
        Ok::<Vec<f32>, anyhow::Error>(decoded.to_whisper_format())
    })
    .await
    .map_err(|e| structured_error("decode_error", &format!("Audio decoding did not complete: {}", e)))?
    .map_err(|e| structured_error("decode_error", &format!("Could not decode the recording audio: {}", e)))?;

    // 5. Run the engine (sherpa-onnx). On any engine error the DB is left untouched:
    //    persistence below only happens after valid diarization spans are returned.
    let options = DiarizeOptions {
        num_speakers,
        cluster_threshold: cluster_threshold.unwrap_or(super::engine::DEFAULT_CLUSTER_THRESHOLD),
        clustering_engine: super::engine::ClusteringEngine::from_str(clustering_engine.as_deref()),
    };
    let preference = ProviderPreference::from_str(provider_preference.as_deref());
    let sherpa_safe = sherpa_dll_safe(&app);
    let outcome = tauri::async_runtime::spawn_blocking(move || {
        run_engine(
            samples_16k,
            options,
            preference,
            sherpa_safe,
            segmentation_path,
            embedding_path,
        )
    })
        .await
        .map_err(|e| structured_error("engine_error", &format!("Speaker recognition did not complete: {}", e)))??;
    let diar_spans = &outcome.spans;

    // 6. Assign by max overlap (pure logic ported from the Python spike) and persist.
    let assignments = assign_all(&spans, &diar_spans)
        .map_err(|e| structured_error("assignment_error", &e))?;
    let mut updated: u64 = 0;
    let mut detected: HashSet<String> = HashSet::new();
    for (span, assignment) in spans.iter().zip(assignments.iter()) {
        if let Some(speaker) = &assignment.speaker {
            if TranscriptsRepository::update_speaker(pool, &span.id, Some(speaker))
                .await
                .map_err(|e| structured_error("db_error", &format!("Could not save a speaker label: {}", e)))?
            {
                updated += 1;
                detected.insert(speaker.clone());
            }
        }
    }

    log::info!(
        "diarize_meeting meeting={} speakers={} updated={} provider_used={} provider_requested={} gpu_effective={} clustering={} elapsed_ms={}",
        meeting_id,
        detected.len(),
        updated,
        outcome.provider_used,
        outcome.provider_requested,
        outcome.gpu_effective,
        outcome.clustering_used,
        started.elapsed().as_millis()
    );

    Ok(DiarizeMeetingResult {
        speakers_detected: detected.len() as u64,
        segments_updated: updated,
        elapsed_ms: started.elapsed().as_millis() as u64,
        provider_used: outcome.provider_used.clone(),
        provider_requested: outcome.provider_requested.clone(),
        gpu_effective: outcome.gpu_effective,
        clustering_used: outcome.clustering_used.clone(),
    })
}

// ---- Round 17: per-meeting speaker display names (rename map) ----

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SpeakerLabelResult {
    pub key: String,
    pub display_name: Option<String>,
    pub segment_count: u64,
}

/// Normalize a user-entered speaker name: collapse whitespace runs to single
/// spaces and trim. Empty after normalization means "remove the mapping"
/// (label falls back to "Speaker N"). Structured validation errors.
fn normalize_speaker_name(raw: &str) -> Result<Option<String>, String> {
    let collapsed: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return Ok(None);
    }
    if collapsed.chars().count() > 80 {
        return Err(structured_error(
            "name_too_long",
            "Speaker name is too long (max 80 characters).",
        ));
    }
    let looks_like_key = collapsed
        .strip_prefix("speaker_")
        .map(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()))
        .unwrap_or(false);
    if looks_like_key {
        return Err(structured_error(
            "name_looks_like_key",
            "That name looks like a system speaker key; please choose a real name.",
        ));
    }
    Ok(Some(collapsed))
}

async fn ensure_meeting_exists(
    pool: &sqlx::SqlitePool,
    meeting_id: &str,
) -> Result<(), String> {
    MeetingsRepository::get_meeting_metadata(pool, meeting_id)
        .await
        .map_err(|e| structured_error("db_error", &format!("Could not load the meeting: {}", e)))?
        .map(|_| ())
        .ok_or_else(|| structured_error("meeting_not_found", "Meeting not found."))
}

/// Distinct diarization speaker keys of a meeting with mapped display names.
#[tauri::command]
pub async fn get_speaker_labels(
    state: State<'_, AppState>,
    meeting_id: String,
) -> Result<Vec<SpeakerLabelResult>, String> {
    let pool = state.db_manager.pool();
    ensure_meeting_exists(pool, &meeting_id).await?;
    let labels = TranscriptsRepository::get_speaker_labels(pool, &meeting_id)
        .await
        .map_err(|e| structured_error("db_error", &format!("Could not load speaker labels: {}", e)))?;
    Ok(labels
        .into_iter()
        .map(|l| SpeakerLabelResult {
            key: l.key,
            display_name: l.display_name,
            segment_count: l.segment_count.max(0) as u64,
        })
        .collect())
}

/// Set or clear the display name of one diarization speaker key.
/// Empty (after normalization) clears the mapping back to "Speaker N".
#[tauri::command]
pub async fn rename_speaker(
    state: State<'_, AppState>,
    meeting_id: String,
    speaker_key: String,
    display_name: String,
) -> Result<(), String> {
    let pool = state.db_manager.pool();
    ensure_meeting_exists(pool, &meeting_id).await?;
    let exists = TranscriptsRepository::speaker_key_exists(pool, &meeting_id, &speaker_key)
        .await
        .map_err(|e| structured_error("db_error", &format!("Could not verify the speaker: {}", e)))?;
    if !exists {
        return Err(structured_error(
            "speaker_not_found",
            "That speaker is not present in this meeting. Run speaker recognition first.",
        ));
    }
    match normalize_speaker_name(&display_name)? {
        None => TranscriptsRepository::delete_speaker_name(pool, &meeting_id, &speaker_key)
            .await
            .map_err(|e| structured_error("db_error", &format!("Could not clear the speaker name: {}", e))),
        Some(name) => TranscriptsRepository::set_speaker_name(pool, &meeting_id, &speaker_key, &name)
            .await
            .map_err(|e| structured_error("db_error", &format!("Could not save the speaker name: {}", e))),
    }
}

/// Batch diarization entry point for import/retranscription (round 18):
/// ensures the pinned models and runs the existing engine chain on the full
/// 16 kHz mono buffer. Provider/clustering preferences come from the caller
/// (resolved from the same localStorage keys the Speakers dialog uses);
/// absent values default exactly like `diarize_meeting`.
pub(crate) async fn diarize_full_buffer<R: Runtime>(
    app: &AppHandle<R>,
    samples: Vec<f32>,
    provider_preference: Option<String>,
    clustering_engine: Option<String>,
    num_speakers: Option<u32>,
) -> Result<DiarizationOutcome, String> {
    let models_dir = app
        .path()
        .app_data_dir()
        .map(|d| d.join("diarization-models"))
        .map_err(|e| structured_error("models_dir", &format!("Could not resolve the app data folder: {}", e)))?;
    let segmentation_path = model_store::ensure_segmentation_model(&models_dir)
        .await
        .map_err(|e| structured_error("model_download_failed", &e))?;
    let embedding_path = model_store::ensure_embedding_model(&models_dir)
        .await
        .map_err(|e| structured_error("model_download_failed", &e))?;
    let options = DiarizeOptions {
        num_speakers,
        cluster_threshold: super::engine::DEFAULT_CLUSTER_THRESHOLD,
        clustering_engine: super::engine::ClusteringEngine::from_str(clustering_engine.as_deref()),
    };
    let preference = ProviderPreference::from_str(provider_preference.as_deref());
    let sherpa_safe = sherpa_dll_safe(app);
    tauri::async_runtime::spawn_blocking(move || {
        run_engine(samples, options, preference, sherpa_safe, segmentation_path, embedding_path)
    })
    .await
    .map_err(|e| structured_error("engine_error", &format!("Speaker recognition did not complete: {}", e)))?
}

#[cfg(test)]
mod speaker_name_tests {
    use super::normalize_speaker_name;

    #[test]
    fn normalize_trims_collapses_and_clears() {
        assert_eq!(normalize_speaker_name(""), Ok(None));
        assert_eq!(normalize_speaker_name("   \t "), Ok(None));
        assert_eq!(
            normalize_speaker_name("  Mario   Rossi ").unwrap(),
            Some("Mario Rossi".to_string())
        );
        assert_eq!(
            normalize_speaker_name("Anne-Marie").unwrap(),
            Some("Anne-Marie".to_string())
        );
    }

    #[test]
    fn normalize_rejects_long_and_key_like_names() {
        let long = "x".repeat(81);
        assert!(normalize_speaker_name(&long).is_err());
        assert!(normalize_speaker_name(&"x".repeat(80)).is_ok());
        assert!(normalize_speaker_name("speaker_12").is_err());
        assert!(normalize_speaker_name("speaker_0").is_err());
        // names merely containing the pattern are fine
        assert!(normalize_speaker_name("speaker_fan").is_ok());
        assert!(normalize_speaker_name("My speaker_12 notes").is_ok());
    }
}
