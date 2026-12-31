//! TinyASR Zipformer (IT/EN, INT8) engine via sherpa-onnx
//! `OfflineRecognizer` (batch/offline only — never used by the live path).
//!
//! Requires the pinned sherpa-onnx native library r21 (rev 22dbc2a3…,
//! Dec 2026) which contains TinyASR (#4641) and the Cohere Nano fixes;
//! the 2.0.4 prebuilt does not know the tiny_asr transducer graphs.
//! See FORK_NOTES §16 and §28.

use sha2::{Digest, Sha256};
use sherpa_onnx::{OfflineRecognizer, OfflineRecognizerConfig, OfflineTransducerModelConfig};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex;

pub const TINYASR_DEFAULT_MODEL_NAME: &str = "tinyasr-it-int8";

pub struct TinyAsrModelSpec {
    pub name: &'static str,
    pub display_name: &'static str,
    pub lang: &'static str,
    pub archive_url: &'static str,
    pub archive_sha256: &'static str,
    pub archive_size: u64,
    /// (file name, pinned SHA-256, size bytes) — the only 4 entries extracted
    /// from the archive (test_wavs/README/LICENSE are skipped).
    pub files: [(&'static str, &'static str, u64); 4],
    pub size_mb: f64,
}

const IT_ARCHIVE_URL: &str =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zipformer-it-int8.tar.bz2";
const EN_ARCHIVE_URL: &str =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-tiny-asr-zipformer-en-int8.tar.bz2";

const SHARED_DECODER_SHA: &str = "38e6f0c5732a846c1063dd127b2357603693d92200f2fc1bc5a94097ae793ef4";
const SHARED_TOKENS_SHA: &str = "b3dccad9f3e6f492c76e189dd3d01086126e47ad5d41537ba2c12e6c73243630";

pub const TINYASR_MODELS: [TinyAsrModelSpec; 2] = [
    TinyAsrModelSpec {
        name: "tinyasr-it-int8",
        display_name: "TinyASR Zipformer IT (INT8)",
        lang: "it",
        archive_url: IT_ARCHIVE_URL,
        // Re-pinned 2027-01-01: k2-fsa re-uploaded the same-named archive
        // (decoder/joiner/tokens unchanged; encoder.int8.onnx +3 bytes).
        archive_sha256: "6fca5b1f25ec0c435dae602e58cc4bd4bac461087ca565eabab0d805adf9e70c",
        archive_size: 55_031_735,
        files: [
            (
                "encoder.int8.onnx",
                "19991bfd1b2d1c1a522977a11d371e97b691852016716f18725563ad8bc5da5d",
                63_834_398,
            ),
            ("decoder.int8.onnx", SHARED_DECODER_SHA, 2_132_870),
            (
                "joiner.int8.onnx",
                "8a49cbe72047d770bff555ba45a4575c86aac0fb187c751d3d76275302bcd1c4",
                2_693_519,
            ),
            ("tokens.txt", SHARED_TOKENS_SHA, 43_879),
        ],
        size_mb: 52.5,
    },
    TinyAsrModelSpec {
        name: "tinyasr-en-int8",
        display_name: "TinyASR Zipformer EN (INT8)",
        lang: "en",
        archive_url: EN_ARCHIVE_URL,
        // Re-pinned 2027-01-01: same upstream re-upload (see IT model above).
        archive_sha256: "b7c21c751167aa720904cf85a12addfc7ee5b0e4b8a0daffe07f636ccc5b65f9",
        archive_size: 54_934_673,
        files: [
            (
                "encoder.int8.onnx",
                "9c82d8d9d8cf6fc7377df6254888208f66ffef330815109b9692cfe762f6be99",
                63_834_398,
            ),
            ("decoder.int8.onnx", SHARED_DECODER_SHA, 2_132_870),
            (
                "joiner.int8.onnx",
                "a06e5673e0348647afc8b6fdd3e892bdfa5522f6fc9e36f22dbb7c3b4ee56ce9",
                2_693_519,
            ),
            ("tokens.txt", SHARED_TOKENS_SHA, 43_879),
        ],
        size_mb: 52.4,
    },
];

pub fn find_spec(name: &str) -> Option<&'static TinyAsrModelSpec> {
    TINYASR_MODELS.iter().find(|s| s.name == name)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

pub fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    Ok(sha256_hex(&bytes))
}

/// All 4 model files present with exact pinned sizes (cheap availability
/// check used by the model list; full hash verification happens at
/// download/load).
pub fn tinyasr_files_present(spec: &TinyAsrModelSpec, dir: &Path) -> bool {
    spec.files.iter().all(|(name, _, size)| {
        std::fs::metadata(dir.join(name))
            .map(|m| m.len() == *size)
            .unwrap_or(false)
    })
}

pub fn verify_tinyasr_files(spec: &TinyAsrModelSpec, dir: &Path) -> Result<(), String> {
    for (name, hash, size) in &spec.files {
        let path = dir.join(name);
        let meta = std::fs::metadata(&path).map_err(|e| {
            format!(
                "TinyASR model file {} ({}) missing: {}",
                name, spec.display_name, e
            )
        })?;
        if meta.len() != *size {
            return Err(format!(
                "TinyASR model file {} has unexpected size {} (expected {})",
                name,
                meta.len(),
                size
            ));
        }
        let actual = sha256_file(&path)?;
        if !actual.eq_ignore_ascii_case(hash) {
            return Err(format!(
                "TinyASR model file {} failed its integrity check (SHA-256 mismatch)",
                name
            ));
        }
    }
    Ok(())
}

pub struct TinyAsrEngine {
    recognizer: OfflineRecognizer,
    model_name: &'static str,
    lang: &'static str,
}

impl TinyAsrEngine {
    /// Load the recognizer from the per-model folder (verifies the 4 pinned
    /// files first). TinyASR is a transducer graph whose model type is read
    /// from ONNX metadata; it requires `decoding_method = greedy_search`
    /// (verified in round 21 CLI smoke: default decoding returns empty text).
    pub fn load(model_dir: &Path, spec: &TinyAsrModelSpec) -> Result<Self, String> {
        verify_tinyasr_files(spec, model_dir)?;
        let mut cfg = OfflineRecognizerConfig::default();
        cfg.model_config.transducer = OfflineTransducerModelConfig {
            encoder: Some(
                model_dir
                    .join(spec.files[0].0)
                    .to_string_lossy()
                    .into_owned(),
            ),
            decoder: Some(
                model_dir
                    .join(spec.files[1].0)
                    .to_string_lossy()
                    .into_owned(),
            ),
            joiner: Some(
                model_dir
                    .join(spec.files[2].0)
                    .to_string_lossy()
                    .into_owned(),
            ),
        };
        cfg.model_config.tokens = Some(
            model_dir
                .join(spec.files[3].0)
                .to_string_lossy()
                .into_owned(),
        );
        cfg.model_config.num_threads = 4;
        cfg.model_config.provider = Some("cpu".to_string());
        cfg.decoding_method = Some("greedy_search".to_string());
        let recognizer = OfflineRecognizer::create(&cfg).ok_or_else(|| {
            format!(
                "failed to initialize TinyASR recognizer ({} — invalid model configuration)",
                spec.display_name
            )
        })?;
        Ok(Self {
            recognizer,
            model_name: spec.name,
            lang: spec.lang,
        })
    }

    pub fn model_name(&self) -> &str {
        self.model_name
    }

    pub fn lang(&self) -> &str {
        self.lang
    }

    /// Transcribe one 16 kHz mono segment (batch VAD chunk or diarize-first slice).
    pub fn transcribe(&self, samples_16k: &[f32]) -> Result<String, String> {
        if samples_16k.is_empty() {
            return Ok(String::new());
        }
        let stream = self.recognizer.create_stream();
        stream.accept_waveform(16000, samples_16k);
        self.recognizer.decode(&stream);
        let result = stream
            .get_result()
            .ok_or_else(|| "TinyASR transcription returned no result".to_string())?;
        Ok(result.text)
    }
}

/// Shared engine holder (mirrors the Cohere/Parakeet engine static pattern).
pub type SharedTinyAsrEngine = Arc<Mutex<TinyAsrEngine>>;

pub fn engine_dir(
    models_dir: PathBuf,
    spec: &TinyAsrModelSpec,
) -> Result<SharedTinyAsrEngine, String> {
    Ok(Arc::new(Mutex::new(TinyAsrEngine::load(&models_dir, spec)?)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_constants_consistent() {
        assert_eq!(TINYASR_MODELS.len(), 2);
        for spec in &TINYASR_MODELS {
            assert_eq!(spec.files.len(), 4);
            assert!(spec.archive_url.starts_with(
                "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
            ));
            assert!(spec.archive_url.ends_with(&format!("{}.tar.bz2", spec.name.replace("tinyasr", "sherpa-onnx-tiny-asr-zipformer"))));
            assert_eq!(spec.archive_sha256.len(), 64);
            assert!(spec.archive_size > 50_000_000);
            assert!(spec.size_mb > 52.0 && spec.size_mb < 53.0);
            for (name, hash, size) in &spec.files {
                assert!(!name.is_empty());
                assert_eq!(hash.len(), 64);
                assert!(*size > 0);
            }
            // Encoder sizes equal across IT/EN; decoder+joiner+tokens sum is shared.
            let total: u64 = spec.files.iter().map(|f| f.2).sum();
            assert_eq!(total, 68_704_666);
        }
        assert_eq!(find_spec("tinyasr-it-int8").unwrap().lang, "it");
        assert_eq!(find_spec("tinyasr-en-int8").unwrap().lang, "en");
        assert_eq!(
            find_spec("tinyasr-it-int8").unwrap().display_name,
            "TinyASR Zipformer IT (INT8)"
        );
        assert_eq!(
            find_spec("tinyasr-en-int8").unwrap().display_name,
            "TinyASR Zipformer EN (INT8)"
        );
        assert!(find_spec("not-a-model").is_none());
        assert!(find_spec(TINYASR_DEFAULT_MODEL_NAME).is_some());
    }

    #[test]
    fn missing_dir_not_available() {
        let spec = find_spec("tinyasr-it-int8").unwrap();
        let dir = std::path::Path::new("Z:/definitely/not/here-tinyasr-test");
        assert!(!tinyasr_files_present(spec, dir));
        let err = verify_tinyasr_files(spec, dir).unwrap_err();
        assert!(err.contains("missing"), "unexpected error: {}", err);
    }

    #[test]
    fn load_missing_model_fails_cleanly() {
        let spec = find_spec("tinyasr-it-int8").unwrap();
        let dir = std::path::Path::new("Z:/definitely/not/here/tinyasr-it-int8");
        let err = TinyAsrEngine::load(dir, spec).err().expect("load must fail without files");
        assert!(err.contains("missing"), "unexpected error: {}", err);
    }

    /// Integration smoke: transcribe the IT FLEURS test wav shipped inside the
    /// pinned tinyasr-it-int8 package (kept in Temp, never in the repo).
    /// Run explicitly: cargo test tinyasr_engine -- --ignored --nocapture
    #[test]
    #[ignore = "needs TinyASR IT files in Temp\\opencode\\tinyasr-r21 + sherpa r21 lib, run explicitly"]
    fn transcribe_it_test_wav() {
        use crate::audio::decoder::decode_audio_file;
        let dir = std::env::var("TINYASR_IT_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                PathBuf::from(
                    r"C:\Users\fabri\AppData\Local\Temp\opencode\tinyasr-r21\sherpa-onnx-tiny-asr-zipformer-it-int8",
                )
            });
        let spec = find_spec("tinyasr-it-int8").unwrap();
        if !tinyasr_files_present(spec, &dir) {
            eprintln!("tinyasr IT smoke skipped: models not in {}", dir.display());
            return;
        }
        let wav = dir.join("test_wavs").join("0.wav");
        let decoded = decode_audio_file(&wav).expect("decode tinyasr IT test wav");
        let samples = decoded.to_whisper_format();
        let engine = TinyAsrEngine::load(&dir, spec).expect("load tinyasr IT engine");
        assert_eq!(engine.lang(), "it");
        assert_eq!(engine.model_name(), "tinyasr-it-int8");
        let text = engine.transcribe(&samples).expect("transcribe tinyasr IT wav");
        eprintln!(
            "TINYASR IT TEST WAV TEXT: {}",
            text.chars().take(300).collect::<String>()
        );
        let lower = text.to_lowercase();
        assert!(
            lower.contains("blog") && lower.contains("strumento"),
            "unexpected TinyASR IT text: {}",
            text
        );
    }
}
