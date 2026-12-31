//! Tauri commands for the Cohere Transcribe 2 Nano model (additive, mirrors
//! the Parakeet model commands): list availability and download the pinned
//! package into the app-data `cohere-models` directory (never in the repo).

use super::engine::{
    cohere_files_present, normalize_language, CohereEngine, SharedCohereEngine,
    COHERE_MODEL_FILES, COHERE_MODEL_NAME, COHERE_TOTAL_SIZE_MB,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager, Runtime};

pub static COHERE_ENGINE: Mutex<Option<SharedCohereEngine>> = Mutex::new(None);

#[derive(Debug, Clone, Serialize)]
pub struct CohereModelInfo {
    pub name: String,
    pub size_mb: f64,
    pub status: String,
}

pub fn cohere_models_dir<R: Runtime>(app: &AppHandle<R>) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("Could not resolve app data folder: {}", e))?
        .join("cohere-models");
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("Could not create Cohere models folder: {}", e))?;
    Ok(dir)
}

#[tauri::command]
pub async fn cohere_get_available_models<R: Runtime>(
    app: AppHandle<R>,
) -> Result<Vec<CohereModelInfo>, String> {
    let dir = cohere_models_dir(&app)?;
    let status = if cohere_files_present(&dir) {
        "Available".to_string()
    } else {
        "Missing".to_string()
    };
    Ok(vec![CohereModelInfo {
        name: COHERE_MODEL_NAME.to_string(),
        size_mb: COHERE_TOTAL_SIZE_MB,
        status,
    }])
}

#[tauri::command]
pub async fn cohere_download_model<R: Runtime>(
    app: AppHandle<R>,
    model_name: String,
) -> Result<(), String> {
    if model_name != COHERE_MODEL_NAME {
        return Err(format!("Unknown Cohere model: {}", model_name));
    }
    let dir = cohere_models_dir(&app)?;
    if cohere_files_present(&dir) {
        // Still verify hashes before declaring ready (cheap enough, one-time).
        super::engine::verify_cohere_files(&dir)?;
        return Ok(());
    }
    let client = reqwest::Client::builder()
        .user_agent(concat!("Meetily/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| format!("Failed to create download client: {}", e))?;

    let total_bytes: u64 = COHERE_MODEL_FILES.iter().map(|f| f.3).sum();
    let mut done_bytes: u64 = 0;
    for (name, url, expected_hash, size) in &COHERE_MODEL_FILES {
        log::info!("Downloading Cohere model file {} ({} bytes)", name, size);
        let resp = client
            .get(*url)
            .send()
            .await
            .map_err(|e| format!("Failed to start download of {}: {}", name, e))?;
        if !resp.status().is_success() {
            return Err(format!("Download of {} failed with status {}", name, resp.status()));
        }
        let part_path = dir.join(format!("{}.part", name));
        let final_path = dir.join(name);
        let mut file = tokio::fs::File::create(&part_path)
            .await
            .map_err(|e| format!("Could not create {}: {}", name, e))?;
        let mut hasher = Sha256::new();
        let mut stream = resp.bytes_stream();
        let mut file_done: u64 = 0;
        while let Some(chunk) = futures_util::StreamExt::next(&mut stream).await {
            let chunk = chunk.map_err(|e| format!("Download interrupted for {}: {}", name, e))?;
            hasher.update(&chunk);
            tokio::io::AsyncWriteExt::write_all(&mut file, &chunk)
                .await
                .map_err(|e| format!("Could not write {}: {}", name, e))?;
            file_done += chunk.len() as u64;
            let overall = done_bytes + file_done;
            let progress = ((overall as f64 / total_bytes as f64) * 100.0).min(100.0);
            let _ = app.emit(
                "cohere-model-download-progress",
                serde_json::json!({
                    "modelName": model_name,
                    "progress": progress,
                    "downloaded_bytes": overall,
                    "total_bytes": total_bytes,
                    "downloaded_mb": overall as f64 / 1_048_576.0,
                    "total_mb": total_bytes as f64 / 1_048_576.0,
                    "status": if progress >= 100.0 { "completed" } else { "downloading" }
                }),
            );
        }
        drop(file);
        let actual = format!("{:x}", hasher.finalize());
        if !actual.eq_ignore_ascii_case(expected_hash) {
            let _ = tokio::fs::remove_file(&part_path).await;
            return Err(format!(
                "Downloaded {} failed its integrity check (SHA-256 mismatch); not used.",
                name
            ));
        }
        tokio::fs::rename(&part_path, &final_path)
            .await
            .map_err(|e| format!("Could not store {}: {}", name, e))?;
        done_bytes += size;
    }
    log::info!("Cohere model {} downloaded and verified", model_name);
    Ok(())
}

/// Get or initialize the shared Cohere engine for (re)loading with a language.
/// Reloads the recognizer when the requested language differs.
pub(crate) fn get_or_init_cohere<R: Runtime>(
    app: &AppHandle<R>,
    language: Option<&str>,
) -> Result<SharedCohereEngine, String> {
    let lang = normalize_language(language);
    let dir = cohere_models_dir(app)?;
    let existing = {
        let guard = COHERE_ENGINE.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().cloned()
    };
    if let Some(engine) = existing {
        let needs_reload = {
            let g = engine.lock().unwrap_or_else(|e| e.into_inner());
            g.language() != lang
        };
        if !needs_reload {
            return Ok(engine);
        }
    }
    let fresh = Arc::new(Mutex::new(CohereEngine::load(&dir, &lang)?));
    let mut guard = COHERE_ENGINE.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some(fresh.clone());
    Ok(fresh)
}

pub(crate) fn unload_cohere() {
    let mut guard = COHERE_ENGINE.lock().unwrap_or_else(|e| e.into_inner());
    *guard = None;
}
