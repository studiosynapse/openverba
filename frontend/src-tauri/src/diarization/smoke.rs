//! Gate D smoke test: run the real sherpa-onnx engine on the synthetic
//! scenario-B WAV from the Italian model spike (LibriVox, public domain)
//! and compare count/DER with the Python round-3a reference numbers.
//!
//! Python reference (TitaNet-Small, scenario B_it3, 139.8 s, 3 speakers):
//! - known count (3): detected 3, DER simplified 9.69 %
//! - auto @0.5: detected 3, DER 9.72 % · @0.6: 3, 9.69 % · @0.7: 3, 9.69 %
//! Rust tolerance declared: known count must be exactly 3 and DER <= 12.5 %;
//! auto @0.65 detected in 2..=4 and DER <= 13.5 % (differences may come from
//! WAV decode path and window_shift_ratio).

#[cfg(test)]
mod tests {
    use crate::audio::decoder::decode_audio_file;
    use crate::diarization::engine::{DiarizationEngine, DiarizeOptions, SherpaEngine};
    use crate::diarization::model_store;
    use crate::diarization::overlap::DiarSpan;
    use std::collections::{HashMap, HashSet};
    use std::path::PathBuf;

    fn repo_root() -> PathBuf {
        // frontend/src-tauri -> repo root is two levels up.
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn scenario_b_paths() -> Option<(PathBuf, PathBuf, PathBuf, PathBuf)> {
        let root = repo_root();
        let wav = root.join("spikes/model-test-it/audio/B_it3.wav");
        let gt = root.join("spikes/model-test-it/ground-truth/B_it3.json");
        let emb = root.join("spikes/model-test-it/models/nemo_en_titanet_small.onnx");
        let seg = root.join("spikes/diarization/models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx");
        if wav.exists() && gt.exists() && emb.exists() && seg.exists() {
            Some((wav, gt, seg, emb))
        } else {
            eprintln!("smoke scenario B skipped: local spike files not found under {}", root.display());
            None
        }
    }

    /// Simplified DER mirroring the Python spike metrics: 10 ms frames,
    /// +/-250 ms collar around GT boundaries excluded, majority-vote
    /// pred->true assignment, miss (no pred on GT speech) counts as error.
    fn simplified_der(gt_turns: &[(f64, f64, i64)], pred: &[DiarSpan]) -> (f64, usize, usize) {
        let duration = gt_turns.iter().map(|t| t.1).fold(0.0f64, f64::max);
        let frame = 0.01f64;
        let collar = 0.25f64;
        let mut boundaries: Vec<f64> = Vec::new();
        for (s, e, _) in gt_turns {
            boundaries.push(*s);
            boundaries.push(*e);
        }
        let mut frames: Vec<(i64, Option<u32>)> = Vec::new(); // (gt, pred)
        let mut t = frame / 2.0;
        while t < duration {
            if boundaries.iter().all(|b| (t - b).abs() > collar) {
                let gt = gt_turns.iter().find(|(s, e, _)| t >= *s && t < *e).map(|x| x.2);
                if let Some(gt) = gt {
                    let pr = pred.iter().find(|d| t >= d.start && t < d.end).map(|d| d.speaker_id);
                    frames.push((gt, pr));
                }
            }
            t += frame;
        }
        // Majority assignment pred -> true.
        let mut votes: HashMap<(u32, i64), usize> = HashMap::new();
        for (gt, pr) in &frames {
            if let Some(pr) = pr {
                *votes.entry((*pr, *gt)).or_insert(0) += 1;
            }
        }
        let mut assign: HashMap<u32, i64> = HashMap::new();
        for (pr, _) in frames.iter().filter_map(|(_, pr)| pr.map(|p| (p, ()))) {
            let best = votes
                .iter()
                .filter(|((k, _), _)| *k == pr)
                .max_by_key(|(_, v)| *v)
                .map(|((_, g), _)| *g);
            if let Some(g) = best {
                assign.insert(pr, g);
            }
        }
        let wrong = frames
            .iter()
            .filter(|(gt, pr)| match pr {
                Some(p) => assign.get(p) != Some(gt),
                None => true,
            })
            .count();
        let der = if frames.is_empty() { 1.0 } else { wrong as f64 / frames.len() as f64 };
        (der, assign.len(), frames.len())
    }

    fn load_gt(path: &std::path::Path) -> Vec<(f64, f64, i64)> {
        let text = std::fs::read_to_string(path).expect("read GT json");
        let v: serde_json::Value = serde_json::from_str(&text).expect("parse GT json");
        v["turns"]
            .as_array()
            .expect("turns array")
            .iter()
            .map(|t| {
                (
                    t["start"].as_f64().expect("start"),
                    t["end"].as_f64().expect("end"),
                    t["speaker"].as_i64().expect("speaker"),
                )
            })
            .collect()
    }

    #[test]
    fn smoke_scenario_b_known_and_auto() {
        let Some((wav, gt_path, seg, emb)) = scenario_b_paths() else {
            return;
        };
        // Pinned-hash verification of the local model files (same constants as runtime).
        assert!(model_store::verify_file(&seg, model_store::SEGMENTATION_MODEL_SHA256));
        assert!(model_store::verify_file(&emb, model_store::EMBEDDING_SHA256));

        let decoded = decode_audio_file(&wav).expect("decode scenario B wav");
        let samples = decoded.to_whisper_format();
        assert_eq!(decoded.sample_rate, 16000);
        let gt = load_gt(&gt_path);
        let engine = SherpaEngine::new(seg, emb);

        // Known count = 3 (Python: detected 3, DER 9.69%).
        let t0 = std::time::Instant::now();
        let known_outcome = engine
            .diarize(&samples, &DiarizeOptions { num_speakers: Some(3), cluster_threshold: 0.65, clustering_engine: crate::diarization::engine::ClusteringEngine::Hac })
            .expect("known-count diarization");
        let known_elapsed = t0.elapsed();
        let known = &known_outcome.spans;
        eprintln!(
            "SMOKE B known provider_used={} requested={} gpu_effective={} elapsed={:.2}s RTF={:.3}",
            known_outcome.provider_used, known_outcome.provider_requested, known_outcome.gpu_effective,
            known_elapsed.as_secs_f64(), known_elapsed.as_secs_f64() / 139.792
        );
        let known_ids: HashSet<u32> = known.iter().map(|d| d.speaker_id).collect();
        let (known_der, _, known_frames) = simplified_der(&gt, &known);
        eprintln!(
            "SMOKE B known(3): detected={} segments={} DER={:.2}% frames={}",
            known_ids.len(), known.len(), known_der * 100.0, known_frames
        );
        assert_eq!(known_ids.len(), 3, "known mode must find exactly 3 speakers");
        assert!(known_der <= 0.125, "known DER {:.2}% over tolerance 12.5% (Python 9.69%)", known_der * 100.0);

        // Automatic @ default 0.65 (Python @0.6/@0.7: detected 3, DER 9.69%).
        let t1 = std::time::Instant::now();
        let auto_outcome = engine.diarize(&samples, &DiarizeOptions::default()).expect("auto diarization");
        let auto_elapsed = t1.elapsed();
        let auto = &auto_outcome.spans;
        eprintln!(
            "SMOKE B auto provider_used={} requested={} gpu_effective={} elapsed={:.2}s RTF={:.3}",
            auto_outcome.provider_used, auto_outcome.provider_requested, auto_outcome.gpu_effective,
            auto_elapsed.as_secs_f64(), auto_elapsed.as_secs_f64() / 139.792
        );
        let auto_ids: HashSet<u32> = auto.iter().map(|d| d.speaker_id).collect();
        let (auto_der, _, _) = simplified_der(&gt, &auto);
        eprintln!(
            "SMOKE B auto(default): detected={} segments={} DER={:.2}%",
            auto_ids.len(), auto.len(), auto_der * 100.0
        );
        assert!(
            (2..=4).contains(&auto_ids.len()),
            "auto detected {} outside declared tolerance 2..=4 (Python: 3)",
            auto_ids.len()
        );
        assert!(auto_der <= 0.135, "auto DER {:.2}% over tolerance 13.5% (Python 9.69%)", auto_der * 100.0);
    }

    fn run_and_check(
        label: &str,
        engine: &dyn crate::diarization::engine::DiarizationEngine,
        samples: &[f32],
        gt: &[(f64, f64, i64)],
        num_speakers: Option<u32>,
        threshold: f32,
        der_limit: f64,
    ) -> Result<(), String> {
        let opts = crate::diarization::engine::DiarizeOptions {
            num_speakers,
            cluster_threshold: threshold,
            clustering_engine: crate::diarization::engine::ClusteringEngine::Hac,
        };
        let t0 = std::time::Instant::now();
        let outcome = engine.diarize(samples, &opts).map_err(|e| e.to_json_string())?;
        let elapsed = t0.elapsed();
        let ids: HashSet<u32> = outcome.spans.iter().map(|d| d.speaker_id).collect();
        let (der, _, _) = simplified_der(gt, &outcome.spans);
        eprintln!(
            "SMOKE {}: detected={} segments={} DER={:.2}% provider_used={} requested={} gpu_effective={} elapsed={:.2}s RTF={:.3}",
            label, ids.len(), outcome.spans.len(), der * 100.0,
            outcome.provider_used, outcome.provider_requested, outcome.gpu_effective,
            elapsed.as_secs_f64(), elapsed.as_secs_f64() / 139.792
        );
        assert_eq!(ids.len(), 3, "{}: detected must be 3", label);
        assert!(
            der <= der_limit,
            "{}: DER {:.2}% over limit {:.1}% (sherpa ref 9.69%)",
            label, der * 100.0, der_limit * 100.0
        );
        Ok(())
    }

    /// Round 6 Step 3: ort-CPU engine on scenario B (known 3 + auto @0.65).
    /// Tolerance: DER <= 11.5% (sherpa ref 9.69%; Python ort prototype measured
    /// 10.73% with miss-dominated decomposition — see FORK_NOTES §14).
    #[test]
    fn smoke_ort_cpu_scenario_b() {
        let Some((wav, gt_path, seg, emb)) = scenario_b_paths() else {
            return;
        };
        let decoded = decode_audio_file(&wav).expect("decode scenario B wav");
        let samples = decoded.to_whisper_format();
        let gt = load_gt(&gt_path);
        let engine = crate::diarization::ort_engine::OrtEngine::new(
            seg, emb, crate::diarization::ort_engine::OrtMode::Cpu);
        run_and_check("ort-cpu known(3)", &engine, &samples, &gt, Some(3), 0.65, 0.115)
            .expect("ort-cpu known");
        run_and_check("ort-cpu auto(0.65)", &engine, &samples, &gt, None, 0.65, 0.115)
            .expect("ort-cpu auto");
    }

    /// Round 6 Step 3: ort-DirectML probe + scenario B run on this AMD machine.
    /// If DirectML session creation/run fails, records the probe evidence and
    /// returns (fallback chain covers it in production); if it runs, asserts
    /// the same count/DER tolerances as ort-cpu and prints RTF evidence.
    #[test]
    fn smoke_ort_dml_scenario_b() {
        use crate::diarization::engine::ORT_DML_COMPILED;
        if !ORT_DML_COMPILED {
            eprintln!("SMOKE ort-dml skipped: ORT_DML_COMPILED=false on this build");
            return;
        }
        let Some((wav, gt_path, seg, emb)) = scenario_b_paths() else {
            return;
        };
        let decoded = decode_audio_file(&wav).expect("decode scenario B wav");
        let samples = decoded.to_whisper_format();
        let gt = load_gt(&gt_path);
        let engine = crate::diarization::ort_engine::OrtEngine::new(
            seg, emb, crate::diarization::ort_engine::OrtMode::Directml);
        match run_and_check("ort-dml known(3)", &engine, &samples, &gt, Some(3), 0.65, 0.115) {
            Ok(()) => {
                run_and_check("ort-dml auto(0.65)", &engine, &samples, &gt, None, 0.65, 0.115)
                    .expect("ort-dml auto");
            }
            Err(e) => {
                eprintln!("SMOKE ort-dml PROBE FAILED: {} (fallback chain covers this in production)", e);
            }
        }
    }

    /// Round 6 Step 3: RTF-only long-audio check (scenario B concatenated x4,
    /// ~9.3 min) comparing ort-cpu vs ort-directml launch overhead amortization.
    /// No DER asserted (synthetic concatenation repeats the same turns).
    /// Run explicitly: cargo test ort_long_rtf -- --ignored --nocapture
    #[test]
    #[ignore = "long RTF measurement (~10 min in debug), run explicitly"]
    fn ort_long_rtf_x4() {
        let Some((wav, _gt, seg, emb)) = scenario_b_paths() else {
            return;
        };
        let decoded = decode_audio_file(&wav).expect("decode scenario B wav");
        let base = decoded.to_whisper_format();
        let mut long = Vec::with_capacity(base.len() * 4);
        for _ in 0..4 {
            long.extend_from_slice(&base);
        }
        let dur = long.len() as f64 / 16000.0;
        for (label, mode) in [
            ("ort-cpu x4", crate::diarization::ort_engine::OrtMode::Cpu),
            ("ort-dml x4", crate::diarization::ort_engine::OrtMode::Directml),
        ] {
            if mode == crate::diarization::ort_engine::OrtMode::Directml
                && !crate::diarization::engine::ORT_DML_COMPILED
            {
                eprintln!("LONG {} skipped: DML not compiled in", label);
                continue;
            }
            let engine = crate::diarization::ort_engine::OrtEngine::new(seg.clone(), emb.clone(), mode);
            let opts = crate::diarization::engine::DiarizeOptions { num_speakers: Some(3), cluster_threshold: 0.65, clustering_engine: crate::diarization::engine::ClusteringEngine::Hac };
            let t0 = std::time::Instant::now();
            match engine.diarize(&long, &opts) {
                Ok(out) => eprintln!(
                    "LONG {}: segments={} provider_used={} gpu_effective={} elapsed={:.1}s RTF={:.3} (audio {:.1}s)",
                    label, out.spans.len(), out.provider_used, out.gpu_effective,
                    t0.elapsed().as_secs_f64(), t0.elapsed().as_secs_f64() / dur, dur
                ),
                Err(e) => eprintln!("LONG {} FAILED: {}", label, e.to_json_string()),
            }
        }
    }

    /// Round 7: sherpa-CPU long-audio RTF-only check (scenario B x4 concatenated).
    /// Needs the sherpa ORT 1.28 DLLs next to the test exe (see FORK_NOTES §15).
    #[test]
    #[ignore = "long RTF measurement, run explicitly with sherpa DLLs in exe dir"]
    fn sherpa_long_rtf_x4() {
        let Some((wav, _gt, seg, emb)) = scenario_b_paths() else {
            return;
        };
        let decoded = decode_audio_file(&wav).expect("decode scenario B wav");
        let base = decoded.to_whisper_format();
        let mut long = Vec::with_capacity(base.len() * 4);
        for _ in 0..4 {
            long.extend_from_slice(&base);
        }
        let dur = long.len() as f64 / 16000.0;
        let engine = crate::diarization::engine::SherpaEngine::new(seg, emb);
        let t0 = std::time::Instant::now();
        let out = engine
            .diarize_with_preference(
                &long,
                &crate::diarization::engine::DiarizeOptions { num_speakers: Some(3), cluster_threshold: 0.65, clustering_engine: crate::diarization::engine::ClusteringEngine::Hac },
                crate::diarization::engine::ProviderPreference::Cpu,
            )
            .expect("sherpa x4");
        eprintln!(
            "LONG sherpa-cpu x4: segments={} provider_used={} elapsed={:.1}s RTF={:.3} (audio {:.1}s)",
            out.spans.len(), out.provider_used, t0.elapsed().as_secs_f64(),
            t0.elapsed().as_secs_f64() / dur, dur
        );
    }

    /// Gate A probe (round 5): try creating+running the sherpa diarizer with
    /// each provider string and report create success/failure + elapsed time
    /// on a 20 s slice. No assertion on GPU providers: this is evidence
    /// gathering on which EPs the shared library really compiled in.
    #[test]
    fn probe_providers() {
        let Some((wav, _gt, seg, emb)) = scenario_b_paths() else {
            return;
        };
        let decoded = decode_audio_file(&wav).expect("decode");
        let samples_full = decoded.to_whisper_format();
        let samples = &samples_full[..20 * 16000];
        for provider in ["cpu", "vulkan", "directml", "cuda"] {
            let config = sherpa_onnx::OfflineSpeakerDiarizationConfig {
                segmentation: sherpa_onnx::OfflineSpeakerSegmentationModelConfig {
                    pyannote: sherpa_onnx::OfflineSpeakerSegmentationPyannoteModelConfig {
                        model: Some(seg.to_string_lossy().into_owned()),
                        window_shift_ratio: 0.1,
                    },
                    provider: Some(provider.to_string()),
                    debug: true,
                    ..Default::default()
                },
                embedding: sherpa_onnx::SpeakerEmbeddingExtractorConfig {
                    model: Some(emb.to_string_lossy().into_owned()),
                    provider: Some(provider.to_string()),
                    ..Default::default()
                },
                clustering: sherpa_onnx::FastClusteringConfig { num_clusters: 3, threshold: 0.65, compute_confidence: false },
                ..Default::default()
            };
            let t0 = std::time::Instant::now();
            match sherpa_onnx::OfflineSpeakerDiarization::create(&config) {
                Some(sd) => {
                    let r = sd.process_with_callback(samples, |_, _| {});
                    eprintln!(
                        "PROBE provider={} create=OK process={:?} elapsed_ms={}",
                        provider, r.map(|x| x.num_segments()), t0.elapsed().as_millis()
                    );
                }
                None => eprintln!("PROBE provider={} create=FAILED elapsed_ms={}", provider, t0.elapsed().as_millis()),
            }
        }
    }

    /// Round 9 Step 2 spike: Cohere Transcribe 2 Nano INT8 via the sherpa
    /// master library (built from pinned source, SHERPA_ONNX_LIB_DIR) through
    /// the same Rust crate API the app integration will use. Whole-file decode
    /// first; on empty result, 25 s chunks (batch VAD segments are <=25 s).
    /// Run explicitly: cargo test cohere_nano_spike -- --ignored --nocapture
    #[test]
    #[ignore = "needs Cohere Nano models in spikes/cohere-spike/models + master sherpa lib, run explicitly"]
    fn cohere_nano_spike_b() {
        use sherpa_onnx::{
            OfflineCohereTranscribeModelConfig, OfflineRecognizer, OfflineRecognizerConfig,
        };
        let root = repo_root();
        let mdir = root.join("spikes/cohere-spike/models");
        let enc = mdir.join("cohere-encoder.int8.onnx");
        let dec = mdir.join("cohere-decoder.int8.onnx");
        let tok = mdir.join("tokens.txt");
        if !(enc.exists() && dec.exists() && tok.exists()) {
            eprintln!("cohere spike skipped: models not in {}", mdir.display());
            return;
        }
        // Pinned hashes (round 5 spike download, §13.D).
        assert!(model_store::verify_file(&enc, "7625f9d004119645e2060e4838ac89eeece62b7908d69b210a4d33af56723104"));
        assert!(model_store::verify_file(&dec, "2cf352c3c11f894d5bee528a5adbaa66751dd541655996085e3fb0d7a52ed706"));
        assert!(model_store::verify_file(&tok, "21ab6cd6f8e45f78021764f2e904e66434ff3a82508463a7f0a218eada320899"));

        let wav = root.join("spikes/model-test-it/audio/B_it3.wav");
        let decoded = decode_audio_file(&wav).expect("decode B wav");
        let samples = decoded.to_whisper_format();
        let duration = samples.len() as f64 / 16000.0;

        for lang in ["it", "auto"] {
            let mut cfg = OfflineRecognizerConfig::default();
            cfg.model_config.cohere_transcribe = OfflineCohereTranscribeModelConfig {
                encoder: Some(enc.to_string_lossy().into_owned()),
                decoder: Some(dec.to_string_lossy().into_owned()),
                language: Some(lang.to_string()),
                use_punct: true,
                use_itn: true,
            };
            cfg.model_config.tokens = Some(tok.to_string_lossy().into_owned());
            cfg.model_config.num_threads = 4;
            cfg.model_config.provider = Some("cpu".to_string());
            let t_load = std::time::Instant::now();
            let rec = match OfflineRecognizer::create(&cfg) {
                Some(r) => r,
                None => {
                    eprintln!("COHERE spike lang={} create=FAILED", lang);
                    continue;
                }
            };
            let load_s = t_load.elapsed().as_secs_f64();

            // Whole-file attempt
            let run_once = |rec: &OfflineRecognizer, chunk: &[f32]| -> (String, Vec<f32>) {
                let stream = rec.create_stream();
                stream.accept_waveform(16000, chunk);
                rec.decode(&stream);
                match stream.get_result() {
                    Some(res) => (res.text, res.timestamps.unwrap_or_default()),
                    None => (String::new(), Vec::new()),
                }
            };
            let t0 = std::time::Instant::now();
            let (mut text, mut ts) = run_once(&rec, &samples);
            let mut mode = "whole";
            if text.trim().is_empty() {
                // 25 s chunk fallback (batch VAD segments are <= 25 s)
                let mut texts = Vec::new();
                let mut all_ts: Vec<f32> = Vec::new();
                let cs = 25 * 16000usize;
                for (i, part) in samples.chunks(cs).enumerate() {
                    let (t, tt) = run_once(&rec, part);
                    texts.push(t);
                    let base = (i * cs) as f32 / 16000.0;
                    all_ts.extend(tt.iter().map(|x| x + base));
                }
                text = texts.join(" ");
                ts = all_ts;
                mode = "chunk25";
            }
            let elapsed = t0.elapsed().as_secs_f64();
            eprintln!(
                "COHERE spike lang={} mode={} load={:.2}s process={:.2}s RTF={:.3} text_chars={} timestamps={} ts_range=({:.2}..{:.2})",
                lang, mode, load_s, elapsed, elapsed / duration, text.chars().count(), ts.len(),
                ts.first().copied().unwrap_or(0.0), ts.last().copied().unwrap_or(0.0)
            );
            eprintln!("COHERE TEXT SAMPLE [{}]: {}", lang, text.chars().take(300).collect::<String>().replace('\n', " "));
            assert!(!text.trim().is_empty(), "Cohere Nano produced empty text (lang={})", lang);
        }
    }

    /// Proves the runtime download path (fresh dir, network) at least once:
    /// downloads both pinned models via model_store and verifies SHA-256.
    /// Run explicitly: cargo test download_models_roundtrip -- --ignored --nocapture
    #[tokio::test]
    #[ignore = "network download roundtrip (40 MB + 7 MB), run explicitly"]
    async fn download_models_roundtrip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let seg = model_store::ensure_segmentation_model(dir.path())
            .await
            .expect("segmentation download");
        assert!(model_store::verify_file(&seg, model_store::SEGMENTATION_MODEL_SHA256));
        let emb = model_store::ensure_embedding_model(dir.path())
            .await
            .expect("embedding download");
        assert!(model_store::verify_file(&emb, model_store::EMBEDDING_SHA256));
        eprintln!("download roundtrip ok: seg={} emb={}", seg.display(), emb.display());
    }

    // ---- Round 11: benchmark lungo realistico (spikes/diarization-bench) ----
    // long6: 792 s, 6 voci (4 IT + 2 EN dichiarate), variazione di canale per
    // parlante, Opus 28k simulato, ~5% overlap, 9 backchannel. GT salvata prima
    // delle inferenze. Run espliciti (ort, DLL 1.22 nella exe-dir):
    //   cargo test long_ort -- --ignored --nocapture
    // DER semplificata di questo modulo: frame a singola etichetta (prima
    // etichetta GT/pred trovata), collar ±250 ms — l'overlap GT è quindi
    // contato contro il primo parlante; confrontare soprattutto conteggi e
    // tra configurazioni. Numeri di riferimento (sherpa Python, §18):
    // auto@0.65 det=13 DER=11.46% · auto@0.9 det=8 DER=12.18% · known6 det=6 DER=21.55%.
    fn long_paths() -> Option<(PathBuf, PathBuf, PathBuf, PathBuf)> {
        let root = repo_root();
        let wav = root.join("spikes/diarization-bench/audio/long6.wav");
        let gt = root.join("spikes/diarization-bench/ground-truth/long6.json");
        let emb = root.join("spikes/model-test-it/models/nemo_en_titanet_small.onnx");
        let seg = root.join("spikes/diarization/models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx");
        if wav.exists() && gt.exists() && emb.exists() && seg.exists() {
            Some((wav, gt, seg, emb))
        } else {
            eprintln!("long bench skipped: files not found under {}", root.display());
            None
        }
    }

    fn run_long_ort(label: &str, num_speakers: Option<u32>, threshold: f32) {
        run_long_ort_mode(label, crate::diarization::ort_engine::OrtMode::Cpu, num_speakers, threshold);
    }

    fn run_long_ort_mode(label: &str, mode: crate::diarization::ort_engine::OrtMode, num_speakers: Option<u32>, threshold: f32) {
        let Some((wav, gt_path, seg, emb)) = long_paths() else {
            return;
        };
        let decoded = decode_audio_file(&wav).expect("decode long6 wav");
        let samples = decoded.to_whisper_format();
        let dur = samples.len() as f64 / 16000.0;
        let gt = load_gt(&gt_path);
        let engine = crate::diarization::ort_engine::OrtEngine::new(seg, emb, mode);
        let opts = crate::diarization::engine::DiarizeOptions {
            num_speakers,
            cluster_threshold: threshold,
            clustering_engine: crate::diarization::engine::ClusteringEngine::Hac,
        };
        let t0 = std::time::Instant::now();
        let out = engine.diarize(&samples, &opts).expect("ort long6");
        let elapsed = t0.elapsed().as_secs_f64();
        let ids: HashSet<u32> = out.spans.iter().map(|d| d.speaker_id).collect();
        let (der, _, _) = simplified_der(&gt, &out.spans);
        eprintln!(
            "LONG6 ort {}: detected={} segments={} DER={:.2}% provider={} elapsed={:.1}s RTF={:.3} audio={:.1}s",
            label, ids.len(), out.spans.len(), der * 100.0, out.provider_used,
            elapsed, elapsed / dur, dur
        );
        eprintln!("LONG6 ort {}: detected_ids={:?}", label, ids);
    }

    #[test]
    #[ignore = "long bench ort auto@0.65 (~800s audio), run explicitly with ORT 1.22 DLLs in exe dir"]
    fn long_ort_auto_065() {
        run_long_ort("auto(0.65)", None, 0.65);
    }

    #[test]
    #[ignore = "long bench ort auto@0.9 (round-11 default), run explicitly"]
    fn long_ort_auto_09() {
        run_long_ort("auto(0.9)", None, 0.9);
    }

    #[test]
    #[ignore = "long bench ort known6, run explicitly"]
    fn long_ort_known6() {
        run_long_ort("known(6)@0.9", Some(6), 0.9);
    }

    /// Round 11 Step 1: same long bench on the DirectML path (the user's GPU
    /// preference) to split session time (DML) vs fbank (Rust CPU).
    #[test]
    #[ignore = "long bench ort-directml auto@0.9, run explicitly with ORT 1.22 DLLs in exe dir"]
    fn long_ort_dml_auto_09() {
        run_long_ort_mode(
            "dml auto(0.9)",
            crate::diarization::ort_engine::OrtMode::Directml,
            None,
            0.9,
        );
    }

    // ---- Round 16: Rust MS-SphereVBx-PF parity vs Python spike (round 15) ----
    /// DER in the Python harness semantics (run_long.evaluate): 10 ms frames,
    /// collar ±250 ms, frames with !=1 GT speaker excluded, pred last-write-wins,
    /// many-to-one majority assignment. Returns (der, wrong_label).
    fn der_python_style(gt_turns: &[(f64, f64, i64)], pred: &[DiarSpan], duration_s: f64) -> (f64, f64) {
        let dt = 0.01f64;
        let n = (duration_s / dt) as usize;
        let mut gt_first = vec![-1i64; n];
        let mut gt_count = vec![0i32; n];
        let mut pred_lab = vec![-1i64; n];
        for i in 0..n {
            let c = (i as f64 + 0.5) * dt;
            for (s, e, spk) in gt_turns {
                if c >= *s && c < *e {
                    gt_count[i] += 1;
                    if gt_first[i] < 0 {
                        gt_first[i] = *spk;
                    }
                }
            }
            for d in pred {
                if c >= d.start && c < d.end {
                    pred_lab[i] = d.speaker_id as i64;
                }
            }
        }
        let mut valid = vec![false; n];
        let mut total = 0usize;
        for i in 0..n {
            if gt_count[i] != 1 {
                continue;
            }
            let c = (i as f64 + 0.5) * dt;
            let mut collar = false;
            for (s, e, _) in gt_turns {
                if (c - *s).abs() < 0.25 || (c - *e).abs() < 0.25 {
                    collar = true;
                    break;
                }
            }
            if !collar {
                valid[i] = true;
                total += 1;
            }
        }
        if total == 0 {
            return (1.0, 1.0);
        }
        let mut votes: HashMap<(i64, i64), usize> = HashMap::new();
        let mut pred_ids: std::collections::HashSet<i64> = std::collections::HashSet::new();
        for i in 0..n {
            if valid[i] && pred_lab[i] >= 0 {
                *votes.entry((pred_lab[i], gt_first[i])).or_insert(0) += 1;
                pred_ids.insert(pred_lab[i]);
            }
        }
        let mut assign: HashMap<i64, i64> = HashMap::new();
        for p in &pred_ids {
            let mut best: Option<(i64, usize)> = None;
            for (g, _) in gt_turns.iter().map(|t| (t.2, ())) {
                let v = votes.get(&(*p, g)).copied().unwrap_or(0);
                if best.map(|(_, bv)| v > bv).unwrap_or(true) {
                    best = Some((g, v));
                }
            }
            if let Some((g, v)) = best {
                if v > 0 {
                    assign.insert(*p, g);
                }
            }
        }
        let mut correct = 0usize;
        let mut present = 0usize;
        for i in 0..n {
            if valid[i] && pred_lab[i] >= 0 {
                present += 1;
                if assign.get(&pred_lab[i]) == Some(&gt_first[i]) {
                    correct += 1;
                }
            }
        }
        (1.0 - correct as f64 / total as f64, (present - correct) as f64 / total as f64)
    }

    #[test]
    #[ignore = "round-16 spherevbx parity on 7 datasets (B/C/E/long6/v2/v3/v4), run explicitly with ORT 1.22 DLLs"]
    fn parity_spherevbx_r16() {
        let root = repo_root();
        let seg = root.join("spikes/diarization/models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx");
        let emb = root.join("spikes/model-test-it/models/nemo_en_titanet_small.onnx");
        let datasets: [(&str, &str, &str); 7] = [
            ("B_it3", "spikes/model-test-it/audio/B_it3.wav", "spikes/model-test-it/ground-truth/B_it3.json"),
            ("C_it4", "spikes/model-test-it/audio/C_it4.wav", "spikes/model-test-it/ground-truth/C_it4.json"),
            ("E_en3", "spikes/model-test-it/audio/E_en3.wav", "spikes/model-test-it/ground-truth/E_en3.json"),
            ("long6", "spikes/diarization-bench/audio/long6.wav", "spikes/diarization-bench/ground-truth/long6.json"),
            ("long6v2", "spikes/spherevbx-spike-v2/audio/long6v2.wav", "spikes/spherevbx-spike-v2/ground-truth/long6v2.json"),
            ("long6v3", "spikes/spherevbx-spike-v3/audio/long6v3.wav", "spikes/spherevbx-spike-v3/ground-truth/long6v3.json"),
            ("long6v4", "spikes/spherevbx-spike-v4/audio/long6v4.wav", "spikes/spherevbx-spike-v4/ground-truth/long6v4.json"),
        ];
        for (name, wav_rel, gt_rel) in datasets {
            let wav = root.join(wav_rel);
            let gt_path = root.join(gt_rel);
            if !wav.exists() || !gt_path.exists() {
                eprintln!("PARITY {}: skipped (missing {})", name, wav.display());
                continue;
            }
            let decoded = decode_audio_file(&wav).expect("decode wav");
            let samples = decoded.to_whisper_format();
            let dur = samples.len() as f64 / 16000.0;
            let gt = load_gt(&gt_path);
            let engine = crate::diarization::ort_engine::OrtEngine::new(
                seg.clone(), emb.clone(), crate::diarization::ort_engine::OrtMode::Cpu);
            let opts = crate::diarization::engine::DiarizeOptions {
                num_speakers: None,
                cluster_threshold: 0.9,
                clustering_engine: crate::diarization::engine::ClusteringEngine::SphereVbx,
            };
            let t0 = std::time::Instant::now();
            let out = engine.diarize(&samples, &opts).expect("ort spherevbx parity");
            let elapsed = t0.elapsed().as_secs_f64();
            let ids: HashSet<u32> = out.spans.iter().map(|d| d.speaker_id).collect();
            let (der, wrong) = der_python_style(&gt, &out.spans, dur);
            eprintln!(
                "PARITY {}: det={} DERpy={:.2}% wrong={:.2}% clustering={} provider={} elapsed={:.1}s RTF={:.3}",
                name, ids.len(), der * 100.0, wrong * 100.0, out.clustering_used,
                out.provider_used, elapsed, elapsed / dur
            );
            assert_eq!(out.clustering_used, "spherevbx-ms", "{}: spherevbx path not taken", name);
        }
    }

    // ---- Round 12: embedding dump for the isolated SphereVBx-PF spike ----
    // TEST-ONLY helper (no production code touched): mirrors the ort_engine.rs
    // extraction (segmentation chunks -> per-(chunk,slot) embeddings ->
    // keep-filter -> HAC@0.9 labels) by copying the relevant logic here, so
    // the spike can cluster the SAME 192-d TitaNet vectors the app produces.
    // Round-trip check: dumped counts/labels must reproduce the known ort
    // results (long6: 1351 candidates, det=7 @0.9; B: 263 candidates, det=3).
    // Run: cargo test dump_embeddings_r12 -- --ignored --nocapture (ORT 1.22 DLLs)
    const D_WINDOW_SIZE: usize = 160_000;
    const D_WINDOW_SHIFT: usize = 16_000;
    const D_RF_SHIFT: usize = 270;
    const D_NUM_SPEAKERS: usize = 3;
    const D_NUM_CLASSES: usize = 7;
    const D_MIN_ACTIVE_RATIO: f32 = 0.2;

    fn dump_powerset() -> [[i32; D_NUM_SPEAKERS]; D_NUM_CLASSES] {
        let mut m = [[0i32; D_NUM_SPEAKERS]; D_NUM_CLASSES];
        m[1] = [1, 0, 0];
        m[2] = [0, 1, 0];
        m[3] = [0, 0, 1];
        m[4] = [1, 1, 0];
        m[5] = [1, 0, 1];
        m[6] = [0, 1, 1];
        m
    }

    fn dump_session(path: &PathBuf) -> ort::session::Session {
        use ort::execution_providers::{CPUExecutionProvider, ExecutionProvider};
        crate::ensure_onnx_runtime_available().expect("ort runtime init");
        ort::session::Session::builder()
            .expect("session builder")
            .with_execution_providers(vec![CPUExecutionProvider::default().build()])
            .expect("execution providers")
            .commit_from_file(path)
            .expect("load onnx model")
    }

    fn dump_segment_chunk(session: &mut ort::session::Session, samples: &[f32]) -> Vec<[i32; D_NUM_SPEAKERS]> {
        use ort::value::TensorRef;
        let view = ndarray::ArrayView3::from_shape((1usize, 1usize, samples.len()), samples).expect("seg shape");
        let inputs = ort::inputs!["x" => TensorRef::from_array_view(view).expect("seg tensor")];
        let outputs = session.run(inputs).expect("segmentation run");
        let y = outputs.get("y").expect("seg output y").try_extract_array::<f32>().expect("seg read");
        let mapping = dump_powerset();
        let dims = y.shape();
        assert_eq!(dims[2], D_NUM_CLASSES);
        let mut labels = Vec::with_capacity(dims[1]);
        for t in 0..dims[1] {
            let mut best = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for c in 0..D_NUM_CLASSES {
                let v = y[[0, t, c]];
                if v > best_val { best_val = v; best = c; }
            }
            labels.push(mapping[best]);
        }
        labels
    }

    fn dump_run_segmentation(session: &mut ort::session::Session, audio: &[f32]) -> Vec<Vec<[i32; D_NUM_SPEAKERS]>> {
        let n = audio.len();
        let mut chunks: Vec<Vec<f32>> = Vec::new();
        if n <= D_WINDOW_SIZE {
            let mut buf = vec![0.0f32; D_WINDOW_SIZE];
            buf[..n].copy_from_slice(audio);
            chunks.push(buf);
        } else {
            let num_chunks = (n - D_WINDOW_SIZE) / D_WINDOW_SHIFT + 1;
            let has_last = (n - D_WINDOW_SIZE) % D_WINDOW_SHIFT > 0;
            let mut p = 0usize;
            for _ in 0..num_chunks {
                chunks.push(audio[p..p + D_WINDOW_SIZE].to_vec());
                p += D_WINDOW_SHIFT;
            }
            if has_last {
                let mut buf = vec![0.0f32; D_WINDOW_SIZE];
                buf[..n - p].copy_from_slice(&audio[p..]);
                chunks.push(buf);
            }
        }
        chunks.iter().map(|c| dump_segment_chunk(session, c)).collect()
    }

    fn dump_embedding(session: &mut ort::session::Session, samples: &[f32]) -> Option<Vec<f32>> {
        use ort::value::TensorRef;
        let (flat, orig_frames) = crate::diarization::fbank::embedding_features(samples);
        if orig_frames == 0 { return None; }
        let padded_frames = flat.len() / crate::diarization::fbank::NUM_MEL_BINS;
        let mut transposed = vec![0.0f32; flat.len()];
        for t in 0..padded_frames {
            for m in 0..crate::diarization::fbank::NUM_MEL_BINS {
                transposed[m * padded_frames + t] = flat[t * crate::diarization::fbank::NUM_MEL_BINS + m];
            }
        }
        let x = ndarray::Array3::from_shape_vec((1usize, crate::diarization::fbank::NUM_MEL_BINS, padded_frames), transposed).expect("emb shape");
        let lens = ndarray::Array1::from_vec(vec![orig_frames as i64]);
        let inputs = ort::inputs![
            "audio_signal" => TensorRef::from_array_view(x.view()).expect("emb tensor"),
            "length" => TensorRef::from_array_view(lens.view()).expect("len tensor"),
        ];
        let outputs = session.run(inputs).expect("embedding run");
        let embs = outputs.get("embs").expect("embs output").try_extract_array::<f32>().expect("embs read");
        let v: Vec<f32> = embs.iter().copied().collect();
        if v.iter().any(|x| x.is_nan()) { None } else { Some(v) }
    }

    fn dump_chunk_speaker_samples(labels: &[Vec<[i32; D_NUM_SPEAKERS]>]) -> (Vec<(usize, usize)>, Vec<Vec<(usize, usize)>>) {
        let mut pairs = Vec::new();
        let mut samples_list: Vec<Vec<(usize, usize)>> = Vec::new();
        for (ci, lab) in labels.iter().enumerate() {
            let nf = lab.len();
            let offset = ci * D_WINDOW_SHIFT;
            for spk in 0..D_NUM_SPEAKERS {
                let active: Vec<bool> = lab.iter().map(|row| row[spk] != 0 && row.iter().sum::<i32>() < 2).collect();
                if active.iter().filter(|&&a| a).count() < 10 { continue; }
                let mut ivs: Vec<(usize, usize)> = Vec::new();
                let mut is_active = false;
                let mut start_idx = 0usize;
                for (k, &a) in active.iter().enumerate() {
                    if a && !is_active { is_active = true; start_idx = k; }
                    else if !a && is_active {
                        is_active = false;
                        ivs.push(((start_idx as f32 / nf as f32 * D_WINDOW_SIZE as f32) as usize + offset,
                                  (k as f32 / nf as f32 * D_WINDOW_SIZE as f32) as usize + offset));
                    }
                }
                if is_active {
                    ivs.push(((start_idx as f32 / nf as f32 * D_WINDOW_SIZE as f32) as usize + offset,
                              ((nf - 1) as f32 / nf as f32 * D_WINDOW_SIZE as f32) as usize + offset));
                }
                pairs.push((ci, spk));
                samples_list.push(ivs);
            }
        }
        (pairs, samples_list)
    }

    fn dump_lround_div(i: usize) -> usize {
        ((i as f32) * (D_WINDOW_SHIFT as f32) / (D_RF_SHIFT as f32)).round() as usize
    }

    fn dump_speakers_per_frame(labels: &[Vec<[i32; D_NUM_SPEAKERS]>]) -> Vec<i32> {
        let nc = labels.len();
        let total = (D_WINDOW_SIZE + (nc - 1) * D_WINDOW_SHIFT) / D_RF_SHIFT + 1;
        let mut count = vec![0.0f32; total];
        let mut weight = vec![0.0f32; total];
        for (i, lab) in labels.iter().enumerate() {
            let start = dump_lround_div(i);
            for (k, row) in lab.iter().enumerate() {
                let idx = start + k;
                if idx < total {
                    count[idx] += row.iter().sum::<i32>() as f32;
                    weight[idx] += 1.0;
                }
            }
        }
        count.iter().zip(weight.iter()).map(|(c, w)| (c / (w + 1e-12) + 0.5) as i32).collect()
    }

    fn dump_one_dataset(name: &str, wav: PathBuf, gt_path: PathBuf, seg: &PathBuf, emb_model: &PathBuf, out_subdir: &str) {
        use crate::diarization::clustering::cluster_embeddings;
        let decoded = decode_audio_file(&wav).expect("decode wav");
        let samples = decoded.to_whisper_format();
        let gt = load_gt(&gt_path);
        let mut seg_session = dump_session(seg);
        let mut emb_session = dump_session(emb_model);
        let labels = dump_run_segmentation(&mut seg_session, &samples);
        let spf = dump_speakers_per_frame(&labels);
        let (pairs, samples_list) = dump_chunk_speaker_samples(&labels);
        let mut embs: Vec<Vec<f32>> = Vec::new();
        let mut keep_pairs: Vec<(usize, usize)> = Vec::new();
        let mut keep_samples: Vec<Vec<(usize, usize)>> = Vec::new();
        for (pair, ivs) in pairs.iter().zip(samples_list.iter()) {
            let mut concat: Vec<f32> = Vec::new();
            for &(s, e) in ivs {
                let end = e.min(samples.len());
                if end > s { concat.extend_from_slice(&samples[s..end]); }
            }
            if concat.is_empty() { continue; }
            if let Some(v) = dump_embedding(&mut emb_session, &concat) {
                embs.push(v);
                keep_pairs.push(*pair);
                keep_samples.push(ivs.clone());
            }
        }
        assert!(!embs.is_empty(), "{}: no embeddings", name);
        let min_samples = (D_MIN_ACTIVE_RATIO * D_WINDOW_SIZE as f32) as usize;
        let totals: Vec<usize> = keep_samples.iter().map(|ivs| {
            ivs.iter().map(|&(s, e)| e.min(samples.len()).saturating_sub(s)).sum()
        }).collect();
        let keep_idx: Vec<usize> = (0..embs.len()).filter(|&i| totals[i] >= min_samples).collect();
        // Rust HAC@0.9 full assignment (mirror of ort_engine keep-filter logic)
        let rust_labels: Vec<u32> = if keep_idx.len() == embs.len() || keep_idx.len() <= 2 {
            cluster_embeddings(&embs, None, 0.9)
        } else {
            let kept_embs: Vec<Vec<f32>> = keep_idx.iter().map(|&i| embs[i].clone()).collect();
            let kept_labels = cluster_embeddings(&kept_embs, None, 0.9);
            let ncl = kept_labels.iter().max().copied().unwrap_or(0) as usize + 1;
            let dim = embs[0].len();
            let mut sums = vec![vec![0.0f32; dim]; ncl];
            for (li, &ki) in kept_labels.iter().zip(keep_idx.iter()) {
                for d in 0..dim { sums[*li as usize][d] += embs[ki][d]; }
            }
            let norm_sums: Vec<Vec<f32>> = sums.iter().map(|s| {
                let nrm = s.iter().map(|x| x * x).sum::<f32>().sqrt();
                if nrm == 0.0 { s.clone() } else { s.iter().map(|x| x / nrm).collect() }
            }).collect();
            let mut out = vec![0u32; embs.len()];
            for (i, e) in embs.iter().enumerate() {
                let en: f32 = e.iter().map(|x| x * x).sum::<f32>().sqrt();
                let mut best = 0usize;
                let mut best_sim = f32::NEG_INFINITY;
                for c in 0..ncl {
                    let sim: f32 = e.iter().zip(norm_sums[c].iter()).map(|(a, b)| a * b).sum::<f32>() / en.max(1e-12);
                    if sim > best_sim { best_sim = sim; best = c; }
                }
                out[i] = best as u32;
            }
            for (li, &ki) in kept_labels.iter().zip(keep_idx.iter()) { out[ki] = *li; }
            out
        };
        let kaps: std::collections::HashSet<usize> = keep_idx.iter().copied().collect();
        let mut emb_json = Vec::with_capacity(embs.len());
        for (i, v) in embs.iter().enumerate() {
            let nrm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            let normed: Vec<f32> = v.iter().map(|x| x / nrm).collect();
            // GT majority by overlap seconds over the clean intervals
            let mut per_spk: std::collections::HashMap<i64, f64> = std::collections::HashMap::new();
            for &(s, e) in &keep_samples[i] {
                let (ss, ee) = (s as f64 / 16000.0, e.min(samples.len()) as f64 / 16000.0);
                for (gs, ge, gspk) in &gt {
                    let ov = (ee.min(*ge) - ss.max(*gs)).max(0.0);
                    if ov > 0.0 { *per_spk.entry(*gspk).or_insert(0.0) += ov; }
                }
            }
            let (gt_maj, gt_ov) = per_spk.iter().max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(k, v)| (Some(*k), *v)).unwrap_or((None, 0.0));
            emb_json.push(serde_json::json!({
                "idx": i,
                "chunk_id": keep_pairs[i].0,
                "slot": keep_pairs[i].1,
                "intervals_samples": keep_samples[i],
                "active_duration_s": totals[i] as f64 / 16000.0,
                "kept": kaps.contains(&i),
                "gt_majority_speaker": gt_maj,
                "gt_overlap_s": gt_ov,
                "rust_hac09_label": rust_labels[i],
                "raw": v,
                "norm": normed,
            }));
        }
        let seg_labels: Vec<Vec<Vec<i32>>> = labels.iter().map(|chunk| {
            chunk.iter().map(|r| r.to_vec()).collect()
        }).collect();
        let payload = serde_json::json!({
            "scenario": name,
            "sample_rate": 16000,
            "duration_s": samples.len() as f64 / 16000.0,
            "dim": embs[0].len(),
            "window_size": D_WINDOW_SIZE,
            "window_shift": D_WINDOW_SHIFT,
            "rf_shift": D_RF_SHIFT,
            "rf_size": 991,
            "min_active_ratio": D_MIN_ACTIVE_RATIO,
            "n_chunks": labels.len(),
            "n_candidates": pairs.len(),
            "n_embeddings": embs.len(),
            "n_kept": keep_idx.len(),
            "speakers_per_frame": spf,
            "segmentation_labels": seg_labels,
            "embeddings": emb_json,
        });
        let out_dir = repo_root().join("spikes").join(out_subdir).join("dumps");
        std::fs::create_dir_all(&out_dir).expect("create dumps dir");
        let out_path = out_dir.join(format!("{}.json", name));
        std::fs::write(&out_path, serde_json::to_string(&payload).expect("serialize dump")).expect("write dump");
        eprintln!(
            "DUMP {}: chunks={} candidates={} embeddings={} kept={} hac09_clusters={} -> {}",
            name, labels.len(), pairs.len(), embs.len(), keep_idx.len(),
            rust_labels.iter().copied().max().map(|m| m + 1).unwrap_or(0),
            out_path.display()
        );
    }

    #[test]
    #[ignore = "round-12 embedding dump (long6+B/C/E), run explicitly with ORT 1.22 DLLs in exe dir"]
    fn dump_embeddings_r12() {
        let root = repo_root();
        let seg = root.join("spikes/diarization/models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx");
        let emb = root.join("spikes/model-test-it/models/nemo_en_titanet_small.onnx");
        for (name, wav_rel, gt_rel) in [
            ("B_it3", "spikes/model-test-it/audio/B_it3.wav", "spikes/model-test-it/ground-truth/B_it3.json"),
            ("C_it4", "spikes/model-test-it/audio/C_it4.wav", "spikes/model-test-it/ground-truth/C_it4.json"),
            ("E_en3", "spikes/model-test-it/audio/E_en3.wav", "spikes/model-test-it/ground-truth/E_en3.json"),
            ("long6", "spikes/diarization-bench/audio/long6.wav", "spikes/diarization-bench/ground-truth/long6.json"),
        ] {
            dump_one_dataset(name, root.join(wav_rel), root.join(gt_rel), &seg, &emb, "spherevbx-spike");
        }
    }

    // Round 14: dump holdout pristino long6-v3 (stesso helper generalizzato).
    #[test]
    #[ignore = "round-14 holdout embedding dump (long6v3), run explicitly with ORT 1.22 DLLs"]
    fn dump_long6v3_r14() {
        let root = repo_root();
        let seg = root.join("spikes/diarization/models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx");
        let emb = root.join("spikes/model-test-it/models/nemo_en_titanet_small.onnx");
        dump_one_dataset(
            "long6v3",
            root.join("spikes/spherevbx-spike-v3/audio/long6v3.wav"),
            root.join("spikes/spherevbx-spike-v3/ground-truth/long6v3.json"),
            &seg, &emb, "spherevbx-spike-v3",
        );
    }

    // Round 15: dump holdout pristino long6-v4 (stesso helper generalizzato).
    #[test]
    #[ignore = "round-15 holdout embedding dump (long6v4), run explicitly with ORT 1.22 DLLs"]
    fn dump_long6v4_r15() {
        let root = repo_root();
        let seg = root.join("spikes/diarization/models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx");
        let emb = root.join("spikes/model-test-it/models/nemo_en_titanet_small.onnx");
        dump_one_dataset(
            "long6v4",
            root.join("spikes/spherevbx-spike-v4/audio/long6v4.wav"),
            root.join("spikes/spherevbx-spike-v4/ground-truth/long6v4.json"),
            &seg, &emb, "spherevbx-spike-v4",
        );
    }

    // Round 13: dump holdout long6-v2 (generalizzazione cfg(test) del dump sopra).
    #[test]
    #[ignore = "round-13 holdout embedding dump (long6v2), run explicitly with ORT 1.22 DLLs"]
    fn dump_long6v2_r13() {
        let root = repo_root();
        let seg = root.join("spikes/diarization/models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx");
        let emb = root.join("spikes/model-test-it/models/nemo_en_titanet_small.onnx");
        dump_one_dataset(
            "long6v2",
            root.join("spikes/spherevbx-spike-v2/audio/long6v2.wav"),
            root.join("spikes/spherevbx-spike-v2/ground-truth/long6v2.json"),
            &seg, &emb, "spherevbx-spike-v2",
        );
    }
}

// ---- Round 22: WER benchmark italiano su FLEURS IT (harness ignored) ----
// Misura i tre modelli dell'app che non hanno una CLI (Parakeet v3, Cohere
// Nano, Whisper large-v3-turbo) sullo stesso subset `spikes/wer-bench/subset.tsv`
// prodotto da `spikes/wer-bench/prep_fleurs.py`. Nessun tocco al codice di
// produzione: solo questo modulo di test. Run esplicito:
//   WER_BENCH_MODE=parakeet|cohere_it|cohere_auto|whisper_turbo \
//   cargo test -p openverba wer_bench_fleurs_it -- --ignored --exact --nocapture
// Env opzionali: WER_BENCH_SUBSET, WER_BENCH_OUT, WER_BENCH_LIMIT (proiezione),
// WER_BENCH_WHISPER_DIR, WER_BENCH_COHERE_DIR, WER_BENCH_PARAKEET_MODELS_ROOT.
#[cfg(test)]
mod wer_bench {
    use crate::audio::decoder::decode_audio_file;
    use std::io::Write;
    use std::path::{Path, PathBuf};

    struct Row {
        id: String,
        wav: String,
        reference: String,
    }

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn load_subset(path: &Path) -> Vec<Row> {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("read subset {}: {}", path.display(), e));
        let mut rows = Vec::new();
        for (i, line) in text.lines().enumerate() {
            if i == 0 && line.starts_with("id\t") {
                continue;
            }
            if line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            assert!(cols.len() >= 4, "subset line {} malformed (need >=4 cols)", i + 1);
            rows.push(Row {
                id: cols[0].to_string(),
                wav: cols[1].to_string(),
                reference: cols[2].to_string(),
            });
        }
        assert!(!rows.is_empty(), "empty subset {}", path.display());
        rows
    }

    enum Engine {
        Parakeet(std::sync::Arc<crate::parakeet_engine::ParakeetEngine>),
        Cohere(crate::cohere_engine::engine::CohereEngine),
        Whisper(crate::whisper_engine::WhisperEngine),
    }

    impl Engine {
        async fn transcribe(&self, samples: Vec<f32>) -> Result<String, String> {
            match self {
                Engine::Parakeet(e) => e
                    .transcribe_audio(samples)
                    .await
                    .map_err(|err| err.to_string()),
                Engine::Cohere(e) => e.transcribe(&samples),
                Engine::Whisper(e) => e
                    .transcribe_audio(samples, Some("it".to_string()))
                    .await
                    .map_err(|err| err.to_string()),
            }
        }
    }

    async fn load_engine(mode: &str, root: &Path) -> (Engine, String, String) {
        match mode {
            "parakeet" => {
                let models_root = std::env::var("WER_BENCH_PARAKEET_MODELS_ROOT")
                    .map(PathBuf::from)
                    .unwrap_or_else(|_| {
                        PathBuf::from(std::env::var("APPDATA").expect("APPDATA"))
                            .join("com.meetily.ai")
                            .join("models")
                    });
                let engine = crate::parakeet_engine::ParakeetEngine::new_with_models_dir(Some(
                    models_root.clone(),
                ))
                .expect("ParakeetEngine::new_with_models_dir");
                let models = engine
                    .discover_models()
                    .await
                    .expect("parakeet discover_models");
                let model = models
                    .iter()
                    .find(|m| m.name.contains("v3"))
                    .unwrap_or_else(|| panic!("no parakeet v3 model in {}", models_root.display()));
                engine
                    .load_model(&model.name)
                    .await
                    .unwrap_or_else(|e| panic!("parakeet load_model({}): {:#}", model.name, e));
                (
                    Engine::Parakeet(std::sync::Arc::new(engine)),
                    format!("Parakeet TDT 0.6b v3 INT8 ({})", model.name),
                    "auto".to_string(),
                )
            }
            "cohere_it" | "cohere_auto" => {
                let lang = if mode == "cohere_it" { "it" } else { "auto" };
                let dir = std::env::var("WER_BENCH_COHERE_DIR")
                    .map(PathBuf::from)
                    .unwrap_or_else(|_| root.join("spikes/cohere-spike/models"));
                let engine = crate::cohere_engine::engine::CohereEngine::load(&dir, lang)
                    .unwrap_or_else(|e| panic!("CohereEngine::load({}, {}): {}", dir.display(), lang, e));
                (
                    Engine::Cohere(engine),
                    "Cohere Transcribe 2 Nano INT8".to_string(),
                    lang.to_string(),
                )
            }
            "whisper_turbo" => {
                let dir = std::env::var("WER_BENCH_WHISPER_DIR")
                    .map(PathBuf::from)
                    .unwrap_or_else(|_| std::env::temp_dir().join("opencode/wer-models"));
                let engine = crate::whisper_engine::WhisperEngine::new_with_models_dir(Some(
                    dir.clone(),
                ))
                .unwrap_or_else(|e| panic!("WhisperEngine::new_with_models_dir: {:#}", e));
                let models = engine
                    .discover_models()
                    .await
                    .expect("whisper discover_models");
                let model = models
                    .iter()
                    .find(|m| m.name == "large-v3-turbo")
                    .unwrap_or_else(|| panic!("no large-v3-turbo entry in {}", dir.display()));
                eprintln!(
                    "WER_BENCH whisper model status={:?} path={}",
                    model.status,
                    model.path.display()
                );
                engine
                    .load_model("large-v3-turbo")
                    .await
                    .unwrap_or_else(|e| panic!("whisper load_model(large-v3-turbo): {:#}", e));
                (
                    Engine::Whisper(engine),
                    "Whisper large-v3-turbo (ggml f16)".to_string(),
                    "it".to_string(),
                )
            }
            other => panic!("unknown WER_BENCH_MODE '{}'", other),
        }
    }

    #[tokio::test]
    #[ignore = "round-22 WER bench FLEURS IT (Parakeet/Cohere/Whisper), run explicitly with WER_BENCH_MODE"]
    async fn wer_bench_fleurs_it() {
        let mode = std::env::var("WER_BENCH_MODE").expect("WER_BENCH_MODE required");
        let root = repo_root();
        let subset_path = std::env::var("WER_BENCH_SUBSET")
            .map(PathBuf::from)
            .unwrap_or_else(|_| root.join("spikes/wer-bench/subset.tsv"));
        let out_path = std::env::var("WER_BENCH_OUT").map(PathBuf::from).unwrap_or_else(|_| {
            root.join(format!("spikes/wer-bench/outputs/{}.jsonl", mode))
        });
        let limit: Option<usize> = std::env::var("WER_BENCH_LIMIT")
            .ok()
            .and_then(|v| v.parse().ok());

        let mut rows = load_subset(&subset_path);
        if let Some(n) = limit {
            rows.truncate(n);
        }
        if let Some(dir) = out_path.parent() {
            std::fs::create_dir_all(dir).expect("create output dir");
        }
        let mut out = std::fs::File::create(&out_path)
            .unwrap_or_else(|e| panic!("create {}: {}", out_path.display(), e));

        let t_wall = std::time::Instant::now();
        let t_load = std::time::Instant::now();
        let (engine, model_label, language) = load_engine(&mode, &root).await;
        let load_s = t_load.elapsed().as_secs_f64();
        eprintln!(
            "WER_BENCH mode={} model='{}' lang={} n={} load={:.2}s out={}",
            mode,
            model_label,
            language,
            rows.len(),
            load_s,
            out_path.display()
        );

        let mut total_audio = 0.0f64;
        let mut total_elapsed = 0.0f64;
        let mut total_decode = 0.0f64;
        let mut empty = 0usize;
        let mut errors = 0usize;
        for (i, row) in rows.iter().enumerate() {
            let wav = PathBuf::from(&row.wav);
            let t_dec = std::time::Instant::now();
            let decoded = decode_audio_file(&wav)
                .unwrap_or_else(|e| panic!("decode {}: {:#}", wav.display(), e));
            let samples = decoded.to_whisper_format();
            let decode_s = t_dec.elapsed().as_secs_f64();
            let duration_s = samples.len() as f64 / 16000.0;

            let t0 = std::time::Instant::now();
            let (hyp, err) = match engine.transcribe(samples).await {
                Ok(text) => (text, None),
                Err(e) => {
                    errors += 1;
                    eprintln!("WER_BENCH ERROR {} on {}: {}", mode, row.id, e);
                    (String::new(), Some(e))
                }
            };
            let elapsed_s = t0.elapsed().as_secs_f64();
            if hyp.trim().is_empty() {
                empty += 1;
            }
            total_audio += duration_s;
            total_elapsed += elapsed_s;
            total_decode += decode_s;

            let rec = serde_json::json!({
                "id": row.id,
                "wav": row.wav,
                "ref": row.reference,
                "hyp": hyp,
                "duration_s": (duration_s * 1000.0).round() / 1000.0,
                "elapsed_s": (elapsed_s * 1000.0).round() / 1000.0,
                "decode_s": (decode_s * 1000.0).round() / 1000.0,
                "error": err,
            });
            writeln!(out, "{}", rec).expect("write jsonl");
            out.flush().expect("flush jsonl");

            if (i + 1) % 10 == 0 || i + 1 == rows.len() {
                eprintln!(
                    "WER_BENCH {} {}/{} audio={:.1}s transcribe={:.1}s rtf={:.3} empty={} errors={}",
                    mode,
                    i + 1,
                    rows.len(),
                    total_audio,
                    total_elapsed,
                    total_elapsed / total_audio.max(1e-9),
                    empty,
                    errors
                );
            }
        }
        let wall_s = t_wall.elapsed().as_secs_f64();
        let rtf = total_elapsed / total_audio.max(1e-9);
        let meta = serde_json::json!({
            "mode": mode,
            "model": model_label,
            "language": language,
            "n": rows.len(),
            "audio_s": (total_audio * 1000.0).round() / 1000.0,
            "transcribe_s": (total_elapsed * 1000.0).round() / 1000.0,
            "rtf": (rtf * 100000.0).round() / 100000.0,
            "load_s": (load_s * 1000.0).round() / 1000.0,
            "wall_s": (wall_s * 1000.0).round() / 1000.0,
            "decode_s": (total_decode * 1000.0).round() / 1000.0,
            "empty_hypotheses": empty,
            "errors": errors,
            "subset": subset_path.to_string_lossy(),
            "out": out_path.to_string_lossy(),
        });
        let meta_path = out_path.with_extension("meta.json");
        std::fs::write(&meta_path, serde_json::to_string_pretty(&meta).unwrap())
            .expect("write meta");
        eprintln!("WER_BENCH DONE {}: {}", mode, meta);
        assert_eq!(errors, 0, "{}: {} transcription errors", mode, errors);
    }
}
