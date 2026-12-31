//! Tauri commands for the TinyASR Zipformer models (additive, mirrors
//! cohere_engine::commands): list availability and download the pinned
//! tar.bz2 package into the app-data `tinyasr-models/<name>/` directory
//! (never in the repo).

use super::engine::{
    find_spec, tinyasr_files_present, verify_tinyasr_files, SharedTinyAsrEngine, TinyAsrEngine,
    TinyAsrModelSpec, TINYASR_MODELS,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager, Runtime};

/// Cached recognizer keyed by model name (`tinyasr-it-int8` / `tinyasr-en-int8`);
/// reloads when the requested model differs.
pub static TINYASR_ENGINE: Mutex<Option<(String, SharedTinyAsrEngine)>> = Mutex::new(None);

#[derive(Debug, Clone, Serialize)]
pub struct TinyAsrModelInfo {
    pub name: String,
    pub size_mb: f64,
    pub status: String,
}

pub fn tinyasr_models_dir<R: Runtime>(app: &AppHandle<R>) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("Could not resolve app data folder: {}", e))?
        .join("tinyasr-models");
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("Could not create TinyASR models folder: {}", e))?;
    Ok(dir)
}

#[tauri::command]
pub async fn tinyasr_get_available_models<R: Runtime>(
    app: AppHandle<R>,
) -> Result<Vec<TinyAsrModelInfo>, String> {
    let root = tinyasr_models_dir(&app)?;
    Ok(TINYASR_MODELS
        .iter()
        .map(|spec| TinyAsrModelInfo {
            name: spec.name.to_string(),
            size_mb: spec.size_mb,
            status: if tinyasr_files_present(spec, &root.join(spec.name)) {
                "Available".to_string()
            } else {
                "Missing".to_string()
            },
        })
        .collect())
}

/// Extract only the 4 pinned model files from the tar.bz2 archive.
/// Matching is by file name (any folder prefix is accepted, so both the
/// `sherpa-onnx-tiny-asr-zipformer-*-int8/` folder and a flat archive work);
/// `test_wavs/`, README and LICENSE entries are skipped. Destination paths
/// are built from our own pinned names (never from the archive path).
pub(crate) fn extract_archive_entries(
    archive: &Path,
    spec: &TinyAsrModelSpec,
    model_dir: &Path,
) -> Result<(), String> {
    let file = std::fs::File::open(archive)
        .map_err(|e| format!("Could not open TinyASR archive: {}", e))?;
    let decoder = bzip2::read::BzDecoder::new(file);
    let mut tar = tar::Archive::new(decoder);
    std::fs::create_dir_all(model_dir)
        .map_err(|e| format!("Could not create TinyASR model folder: {}", e))?;
    let wanted: Vec<&str> = spec.files.iter().map(|f| f.0).collect();
    let mut extracted: Vec<String> = Vec::new();
    let entries = tar
        .entries()
        .map_err(|e| format!("Could not read TinyASR archive: {}", e))?;
    for entry in entries {
        let mut entry = entry.map_err(|e| format!("Could not read TinyASR archive entry: {}", e))?;
        let path = entry
            .path()
            .map_err(|e| format!("Invalid path in TinyASR archive: {}", e))?
            .into_owned();
        let file_name = match path.file_name().and_then(|n| n.to_str()) {
            Some(n) => n.to_string(),
            None => continue,
        };
        if !wanted.contains(&file_name.as_str()) || !entry.header().entry_type().is_file() {
            continue;
        }
        let dest = model_dir.join(&file_name);
        let mut out = std::fs::File::create(&dest)
            .map_err(|e| format!("Could not create {}: {}", file_name, e))?;
        std::io::copy(&mut entry, &mut out)
            .map_err(|e| format!("Could not extract {}: {}", file_name, e))?;
        if !extracted.iter().any(|e| e == &file_name) {
            extracted.push(file_name);
        }
    }
    for (name, _, _) in &spec.files {
        if !extracted.iter().any(|e| e == name) {
            return Err(format!(
                "TinyASR archive for {} is missing {}",
                spec.display_name, name
            ));
        }
    }
    Ok(())
}

#[tauri::command]
pub async fn tinyasr_download_model<R: Runtime>(
    app: AppHandle<R>,
    model_name: String,
) -> Result<(), String> {
    let spec = find_spec(&model_name)
        .ok_or_else(|| format!("Unknown TinyASR model: {}", model_name))?;
    let root = tinyasr_models_dir(&app)?;
    let model_dir = root.join(spec.name);
    if tinyasr_files_present(spec, &model_dir) {
        // Verify all per-file hashes before declaring ready.
        return verify_tinyasr_files(spec, &model_dir);
    }

    let part_path = root.join(format!("{}.tar.bz2.part", spec.name));
    let archive_path = root.join(format!("{}.tar.bz2", spec.name));
    let download_result: Result<(), String> = async {
        let client = reqwest::Client::builder()
            .user_agent(concat!("OpenVerba/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|e| format!("Failed to create download client: {}", e))?;
        log::info!(
            "Downloading TinyASR archive {} ({} bytes)",
            spec.display_name,
            spec.archive_size
        );
        let resp = client
            .get(spec.archive_url)
            .send()
            .await
            .map_err(|e| format!("Failed to start download of {}: {}", spec.display_name, e))?;
        if !resp.status().is_success() {
            return Err(format!(
                "Download of {} failed with status {}",
                spec.display_name,
                resp.status()
            ));
        }
        let total_bytes = spec.archive_size;
        let mut file = tokio::fs::File::create(&part_path)
            .await
            .map_err(|e| format!("Could not create TinyASR archive file: {}", e))?;
        let mut hasher = Sha256::new();
        let mut stream = resp.bytes_stream();
        let mut downloaded: u64 = 0;
        while let Some(chunk) = futures_util::StreamExt::next(&mut stream).await {
            let chunk = chunk
                .map_err(|e| format!("Download interrupted for {}: {}", spec.display_name, e))?;
            hasher.update(&chunk);
            tokio::io::AsyncWriteExt::write_all(&mut file, &chunk)
                .await
                .map_err(|e| format!("Could not write TinyASR archive: {}", e))?;
            downloaded += chunk.len() as u64;
            let progress = ((downloaded as f64 / total_bytes as f64) * 100.0).min(100.0);
            let _ = app.emit(
                "tinyasr-model-download-progress",
                serde_json::json!({
                    "modelName": spec.name,
                    "progress": progress,
                    "downloaded_bytes": downloaded,
                    "total_bytes": total_bytes,
                    "downloaded_mb": downloaded as f64 / 1_048_576.0,
                    "total_mb": total_bytes as f64 / 1_048_576.0,
                    "status": if progress >= 100.0 { "completed" } else { "downloading" }
                }),
            );
        }
        drop(file);
        let actual = format!("{:x}", hasher.finalize());
        if !actual.eq_ignore_ascii_case(spec.archive_sha256) {
            return Err(
                "Downloaded TinyASR archive failed its integrity check (SHA-256 mismatch); not used."
                    .to_string(),
            );
        }
        tokio::fs::rename(&part_path, &archive_path)
            .await
            .map_err(|e| format!("Could not store TinyASR archive: {}", e))?;
        Ok(())
    }
    .await;
    if let Err(e) = download_result {
        let _ = tokio::fs::remove_file(&part_path).await;
        return Err(e);
    }

    // Extraction + per-file hash verification off the async runtime.
    let archive_for_extract = archive_path.clone();
    let model_dir_for_extract = model_dir.clone();
    let extract_result = tokio::task::spawn_blocking(move || -> Result<(), String> {
        extract_archive_entries(&archive_for_extract, spec, &model_dir_for_extract)?;
        verify_tinyasr_files(spec, &model_dir_for_extract)
    })
    .await
    .map_err(|e| format!("TinyASR extraction task failed: {}", e))?;
    let _ = tokio::fs::remove_file(&archive_path).await;
    if let Err(e) = extract_result {
        let _ = std::fs::remove_dir_all(&model_dir);
        return Err(e);
    }

    log::info!("TinyASR model {} downloaded and verified", model_name);
    Ok(())
}

/// Get or initialize the shared TinyASR engine for a model name.
/// Reloads the recognizer when the requested model differs (IT <-> EN).
pub(crate) fn get_or_init_tinyasr<R: Runtime>(
    app: &AppHandle<R>,
    model_name: &str,
) -> Result<SharedTinyAsrEngine, String> {
    let spec =
        find_spec(model_name).ok_or_else(|| format!("Unknown TinyASR model: {}", model_name))?;
    let root = tinyasr_models_dir(app)?;
    {
        let guard = TINYASR_ENGINE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cached_name, engine)) = guard.as_ref() {
            if cached_name == model_name {
                return Ok(engine.clone());
            }
        }
    }
    let model_dir = root.join(spec.name);
    let fresh = Arc::new(Mutex::new(TinyAsrEngine::load(&model_dir, spec)?));
    let mut guard = TINYASR_ENGINE.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some((model_name.to_string(), fresh.clone()));
    Ok(fresh)
}

pub(crate) fn unload_tinyasr() {
    let mut guard = TINYASR_ENGINE.lock().unwrap_or_else(|e| e.into_inner());
    *guard = None;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_test_archive(path: &Path, entries: &[(&str, &[u8])]) {
        let file = std::fs::File::create(path).unwrap();
        let encoder = bzip2::write::BzEncoder::new(file, bzip2::Compression::default());
        let mut builder = tar::Builder::new(encoder);
        for (name, data) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            builder
                .append_data(&mut header, format!("pkg-folder/{}", name), *data)
                .unwrap();
        }
        let encoder = builder.into_inner().unwrap();
        let file = encoder.finish().unwrap();
        let mut file = file;
        file.flush().unwrap();
    }

    #[test]
    fn extract_archive_only_four_pinned_files() {
        let tmp = tempfile::tempdir().unwrap();
        let archive = tmp.path().join("tinyasr.tar.bz2");
        write_test_archive(
            &archive,
            &[
                ("encoder.int8.onnx", b"enc"),
                ("decoder.int8.onnx", b"dec"),
                ("joiner.int8.onnx", b"joi"),
                ("tokens.txt", b"tok"),
                ("test_wavs/0.wav", b"wav-not-extracted"),
                ("README.md", b"readme-not-extracted"),
            ],
        );
        let spec = find_spec("tinyasr-it-int8").unwrap();
        let model_dir = tmp.path().join("tinyasr-it-int8");
        extract_archive_entries(&archive, spec, &model_dir).unwrap();
        let mut names: Vec<String> = std::fs::read_dir(&model_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(
            names,
            vec![
                "decoder.int8.onnx",
                "encoder.int8.onnx",
                "joiner.int8.onnx",
                "tokens.txt"
            ]
        );
        assert!(!model_dir.join("test_wavs").exists());
        assert!(!model_dir.join("README.md").exists());
        // Availability needs the pinned sizes; hash check rejects dummy bytes.
        assert!(!tinyasr_files_present(spec, &model_dir));
        assert!(verify_tinyasr_files(spec, &model_dir).is_err());
    }

    #[test]
    fn extract_archive_missing_file_is_error() {
        let tmp = tempfile::tempdir().unwrap();
        let archive = tmp.path().join("tinyasr-missing.tar.bz2");
        write_test_archive(
            &archive,
            &[
                ("encoder.int8.onnx", b"enc"),
                ("decoder.int8.onnx", b"dec"),
                ("joiner.int8.onnx", b"joi"),
            ],
        );
        let spec = find_spec("tinyasr-en-int8").unwrap();
        let model_dir = tmp.path().join("tinyasr-en-int8");
        let err = extract_archive_entries(&archive, spec, &model_dir).unwrap_err();
        assert!(err.contains("missing tokens.txt"), "unexpected error: {}", err);
    }

    #[test]
    fn unknown_model_spec_rejected() {
        assert!(find_spec("tinyasr-fr-int8").is_none());
    }
}
