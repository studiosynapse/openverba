//! Cohere Transcribe 2 Nano (450M, INT8) engine via sherpa-onnx
//! `OfflineRecognizer` (batch/offline only — never used by the live path).
//!
//! Requires a sherpa-onnx native library at/after the upstream Nano fixes
//! (Dec 2026, post-2.0.4): with the 2.0.4 prebuilt the runtime rejects the
//! Nano graphs (empty text). See FORK_NOTES §16.

use sha2::{Digest, Sha256};
use sherpa_onnx::{
    OfflineCohereTranscribeModelConfig, OfflineRecognizer, OfflineRecognizerConfig,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex;

pub const COHERE_MODEL_NAME: &str = "cohere-transcribe-2-nano-int8";
pub const COHERE_DISPLAY_NAME: &str = "Cohere Transcribe 2 Nano (450M)";

/// (file name, download URL, pinned SHA-256, size bytes)
pub const COHERE_MODEL_FILES: [(&str, &str, &str, u64); 3] = [
    (
        "cohere-encoder.int8.onnx",
        "https://huggingface.co/csukuangfj/sherpa-onnx-cohere-transcribe-2.0-nano-int8/resolve/main/cohere-encoder.int8.onnx",
        "7625f9d004119645e2060e4838ac89eeece62b7908d69b210a4d33af56723104",
        754_558_826,
    ),
    (
        "cohere-decoder.int8.onnx",
        "https://huggingface.co/csukuangfj/sherpa-onnx-cohere-transcribe-2.0-nano-int8/resolve/main/cohere-decoder.int8.onnx",
        "2cf352c3c11f894d5bee528a5adbaa66751dd541655996085e3fb0d7a52ed706",
        199_935_724,
    ),
    (
        "tokens.txt",
        "https://huggingface.co/csukuangfj/sherpa-onnx-cohere-transcribe-2.0-nano-int8/resolve/main/tokens.txt",
        "21ab6cd6f8e45f78021764f2e904e66434ff3a82508463a7f0a218eada320899",
        207_432,
    ),
];

pub const COHERE_TOTAL_SIZE_MB: f64 = 910.0;

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

pub fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    Ok(sha256_hex(&bytes))
}

/// All model files present with exact pinned sizes (cheap availability check
/// used by the model list; full hash verification happens at download/load).
pub fn cohere_files_present(dir: &Path) -> bool {
    COHERE_MODEL_FILES
        .iter()
        .all(|(name, _, _, size)| {
            std::fs::metadata(dir.join(name))
                .map(|m| m.len() == *size)
                .unwrap_or(false)
        })
}

pub fn verify_cohere_files(dir: &Path) -> Result<(), String> {
    for (name, _, hash, size) in &COHERE_MODEL_FILES {
        let path = dir.join(name);
        let meta = std::fs::metadata(&path)
            .map_err(|e| format!("Cohere model file {} missing: {}", name, e))?;
        if meta.len() != *size {
            return Err(format!(
                "Cohere model file {} has unexpected size {} (expected {})",
                name, meta.len(), size
            ));
        }
        let actual = sha256_file(&path)?;
        if !actual.eq_ignore_ascii_case(hash) {
            return Err(format!(
                "Cohere model file {} failed its integrity check (SHA-256 mismatch)",
                name
            ));
        }
    }
    Ok(())
}

/// Map a dialog language selection to a sherpa Cohere language string.
/// `auto` is supported by the Nano runtime (verified in spike); explicit
/// codes pass through lowercased; missing/empty becomes `auto`.
pub fn normalize_language(language: Option<&str>) -> String {
    match language {
        Some(v) if !v.trim().is_empty() => v.trim().to_lowercase(),
        _ => "auto".to_string(),
    }
}

pub struct CohereEngine {
    recognizer: OfflineRecognizer,
    language: String,
}

impl CohereEngine {
    pub fn load(models_dir: &Path, language: &str) -> Result<Self, String> {
        verify_cohere_files(models_dir)?;
        let mut cfg = OfflineRecognizerConfig::default();
        cfg.model_config.cohere_transcribe = OfflineCohereTranscribeModelConfig {
            encoder: Some(
                models_dir
                    .join(COHERE_MODEL_FILES[0].0)
                    .to_string_lossy()
                    .into_owned(),
            ),
            decoder: Some(
                models_dir
                    .join(COHERE_MODEL_FILES[1].0)
                    .to_string_lossy()
                    .into_owned(),
            ),
            language: Some(language.to_string()),
            use_punct: true,
            use_itn: true,
        };
        cfg.model_config.tokens = Some(
            models_dir
                .join(COHERE_MODEL_FILES[2].0)
                .to_string_lossy()
                .into_owned(),
        );
        cfg.model_config.num_threads = 4;
        cfg.model_config.provider = Some("cpu".to_string());
        let recognizer = OfflineRecognizer::create(&cfg)
            .ok_or_else(|| "failed to initialize Cohere recognizer (invalid model configuration)".to_string())?;
        Ok(Self {
            recognizer,
            language: language.to_string(),
        })
    }

    pub fn language(&self) -> &str {
        &self.language
    }

    /// Transcribe one 16 kHz mono segment (batch VAD chunk, <= ~25 s upstream).
    pub fn transcribe(&self, samples_16k: &[f32]) -> Result<String, String> {
        if samples_16k.is_empty() {
            return Ok(String::new());
        }
        let stream = self.recognizer.create_stream();
        stream.accept_waveform(16000, samples_16k);
        self.recognizer.decode(&stream);
        let result = stream
            .get_result()
            .ok_or_else(|| "Cohere transcription returned no result".to_string())?;
        Ok(result.text)
    }
}

/// Shared engine holder (mirrors the Parakeet engine static pattern).
pub type SharedCohereEngine = Arc<Mutex<CohereEngine>>;

pub fn engine_dir(models_dir: PathBuf, language: &str) -> Result<SharedCohereEngine, String> {
    Ok(Arc::new(Mutex::new(CohereEngine::load(&models_dir, language)?)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_normalization() {
        assert_eq!(normalize_language(None), "auto");
        assert_eq!(normalize_language(Some("")), "auto");
        assert_eq!(normalize_language(Some("  ")), "auto");
        assert_eq!(normalize_language(Some("IT")), "it");
        assert_eq!(normalize_language(Some(" en ")), "en");
        assert_eq!(normalize_language(Some("auto")), "auto");
    }

    #[test]
    fn model_constants_consistent() {
        assert_eq!(COHERE_MODEL_FILES.len(), 3);
        let total: u64 = COHERE_MODEL_FILES.iter().map(|f| f.3).sum();
        assert_eq!(total, 954_701_982);
        for (_, url, hash, _) in &COHERE_MODEL_FILES {
            assert!(url.starts_with("https://huggingface.co/csukuangfj/"));
            assert_eq!(hash.len(), 64);
        }
    }

    /// Integration smoke: transcribe the first GT turn slice of scenario B
    /// through the production CohereEngine (needs local spike models +
    /// master sherpa lib via SHERPA_ONNX_LIB_DIR). Run explicitly.
    #[test]
    #[ignore = "needs Cohere models in spikes/cohere-spike/models, run explicitly"]
    fn transcribe_gt_turn_slice() {
        use crate::audio::decoder::decode_audio_file;
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join("spikes/cohere-spike/models");
        if !cohere_files_present(&dir) {
            eprintln!("cohere slice test skipped: models not in {}", dir.display());
            return;
        }
        let wav = root.join("spikes/model-test-it/audio/B_it3.wav");
        let decoded = decode_audio_file(&wav).expect("decode B");
        let samples = decoded.to_whisper_format();
        let engine = CohereEngine::load(&dir, "it").expect("load cohere engine");
        assert_eq!(engine.language(), "it");
        let slice = &samples[..(9.122 * 16000.0) as usize];
        let text = engine.transcribe(slice).expect("transcribe slice");
        eprintln!("COHERE ENGINE SLICE TEXT: {}", text.chars().take(200).collect::<String>());
        assert!(!text.trim().is_empty(), "cohere engine produced empty text on GT slice");
    }

    #[test]
    fn missing_dir_not_available() {
        let dir = std::path::Path::new("Z:/definitely/not/here-cohere-test");
        assert!(!cohere_files_present(dir));
        assert!(verify_cohere_files(dir).is_err());
    }
}
