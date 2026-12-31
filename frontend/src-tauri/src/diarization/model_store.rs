//! Runtime model download + SHA-256 integrity verification for diarization.
//!
//! Weights are NEVER bundled in the repository or the installer (round-3 legal
//! strategy (ii), see docs/release/LICENSE-AUDIT.md): they are downloaded from the
//! upstream k2-fsa sherpa-onnx releases, mirroring the existing
//! `*_download_model` pattern (Whisper/Parakeet), and verified against pinned
//! SHA-256 hashes before use.
//!
//! Pinned hashes were measured on the local files of the round-3a spike
//! (`spikes/model-test-it/`, FORK_NOTES §10.2) and must be re-verified on every
//! download because the upstream release assets can be re-uploaded.

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// pyannote segmentation 3.0 (MIT) — `model.onnx` inside the tarball below.
pub const SEGMENTATION_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2";
pub const SEGMENTATION_MODEL_SHA256: &str =
    "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079";
pub const SEGMENTATION_FILE_NAME: &str = "pyannote-segmentation-3.0.onnx";

/// NVIDIA TitaNet-Small embedding (strategy (ii): runtime download, see audit).
/// Fallback if legal review rejects it: WeSpeaker-LM (CC-BY-4.0),
/// `wespeaker_en_voxceleb_resnet34_LM.onnx`,
/// SHA-256 ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b.
pub const EMBEDDING_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx";
pub const EMBEDDING_SHA256: &str =
    "ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e";
pub const EMBEDDING_FILE_NAME: &str = "nemo_en_titanet_small.onnx";

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

fn sha256_of_file(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("Could not read model file {}: {}", path.display(), e))?;
    Ok(sha256_hex(&bytes))
}

/// Returns true if `path` exists and matches the pinned hash `expected`.
pub fn verify_file(path: &Path, expected: &str) -> bool {
    if !path.exists() {
        return false;
    }
    match sha256_of_file(path) {
        Ok(actual) => actual.eq_ignore_ascii_case(expected),
        Err(_) => false,
    }
}

async fn download_to_part(url: &str, dest: &Path) -> Result<PathBuf, String> {
    let client = reqwest::Client::builder()
        .user_agent(concat!("Meetily/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| format!("Failed to create download client: {}", e))?;
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("Failed to start model download: {}", e))?;
    if !response.status().is_success() {
        return Err(format!(
            "Model download failed with status {}",
            response.status()
        ));
    }
    let bytes = response
        .bytes()
        .await
        .map_err(|e| format!("Failed to read model download: {}", e))?;
    let part = dest.with_extension("part");
    std::fs::write(&part, &bytes)
        .map_err(|e| format!("Failed to write model file: {}", e))?;
    Ok(part)
}

/// Ensures the embedding model exists in `dir` with the pinned SHA-256,
/// downloading it (and verifying) when missing or corrupt.
pub async fn ensure_embedding_model(dir: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("Failed to create diarization models directory: {}", e))?;
    let dest = dir.join(EMBEDDING_FILE_NAME);
    if verify_file(&dest, EMBEDDING_SHA256) {
        return Ok(dest);
    }
    let part = download_to_part(EMBEDDING_URL, &dest).await?;
    if !verify_file(&part, EMBEDDING_SHA256) {
        let _ = std::fs::remove_file(&part);
        return Err(
            "Downloaded speaker model failed its integrity check (SHA-256 mismatch); not used."
                .to_string(),
        );
    }
    std::fs::rename(&part, &dest)
        .map_err(|e| format!("Failed to store speaker model: {}", e))?;
    Ok(dest)
}

/// Ensures the segmentation model (`model.onnx` from the upstream tarball)
/// exists in `dir` with the pinned SHA-256, extracting it when needed.
pub async fn ensure_segmentation_model(dir: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("Failed to create diarization models directory: {}", e))?;
    let dest = dir.join(SEGMENTATION_FILE_NAME);
    if verify_file(&dest, SEGMENTATION_MODEL_SHA256) {
        return Ok(dest);
    }
    let part = download_to_part(SEGMENTATION_URL, &dest).await?;
    let bytes = std::fs::read(&part)
        .map_err(|e| format!("Failed to read segmentation archive: {}", e))?;
    let _ = std::fs::remove_file(&part);

    // The upstream tarball contains `model.onnx` (fp32). Extract only that file.
    let decoder = bzip2::read::BzDecoder::new(&bytes[..]);
    let mut archive = tar::Archive::new(decoder);
    let entries = archive
        .entries()
        .map_err(|e| format!("Failed to read segmentation archive: {}", e))?;
    for entry in entries {
        let mut entry = entry.map_err(|e| format!("Failed to read archive entry: {}", e))?;
        let entry_path = entry.path().map_err(|e| format!("Invalid archive path: {}", e))?;
        if entry_path.file_name().map(|n| n == "model.onnx").unwrap_or(false) {
            let mut buf: Vec<u8> = Vec::new();
            std::io::Read::read_to_end(&mut entry, &mut buf)
                .map_err(|e| format!("Failed to extract segmentation model: {}", e))?;
            if !sha256_hex(&buf).eq_ignore_ascii_case(SEGMENTATION_MODEL_SHA256) {
                return Err(
                    "Extracted segmentation model failed its integrity check (SHA-256 mismatch); not used."
                        .to_string(),
                );
            }
            std::fs::write(&dest, &buf)
                .map_err(|e| format!("Failed to store segmentation model: {}", e))?;
            return Ok(dest);
        }
    }
    Err("Segmentation model not found inside the downloaded archive.".to_string())
}
