//! Direct-ONNX diarization engine (round 6): pyannote segmentation +
//! TitaNet-Small embedding via the `ort` crate, replicating sherpa-onnx's
//! C++ diarization pipeline (see FORK_NOTES §14.Step1 for the source-level
//! mapping). Runs on CPU EP or DirectML EP (Windows) with identical code;
//! the caller (commands.rs) owns the fallback chain and honest reporting.

use super::clustering::cluster_embeddings;
use super::engine::{DiarizationEngine, DiarizationError, DiarizationOutcome, DiarizeOptions};
use super::fbank;
use super::overlap::DiarSpan;
use ndarray::{Array2, Array3, IxDyn};
use ort::execution_providers::{CPUExecutionProvider, ExecutionProvider};
use ort::session::Session;
use ort::value::TensorRef;
use std::collections::HashMap;
use std::path::PathBuf;

// Segmentation graph metadata (from the ONNX file itself, §14.Step1).
const WINDOW_SIZE: usize = 160_000; // samples (10 s @16k)
const WINDOW_SHIFT: usize = 16_000; // ratio 0.1 * window_size
const RF_SIZE: usize = 991; // receptive_field_size (samples)
const RF_SHIFT: usize = 270; // receptive_field_shift (samples)
const NUM_SEG_SPEAKERS: usize = 3;
const NUM_CLASSES: usize = 7;
const MIN_DURATION_ON: f32 = 0.3;
const MIN_DURATION_OFF: f32 = 0.5;
// Round-11 variant measured and discarded: raising this to 0.35 (centroids
// only from >=3.5 s chunk-speaker activity) gave auto@0.9 det=5/DER 22.8% on
// the long bench vs det=7/DER 13.2% at 0.2 — keep sherpa parity value 0.2.
const MIN_ACTIVE_RATIO: f32 = 0.2;

fn powerset_mapping() -> [[i32; NUM_SEG_SPEAKERS]; NUM_CLASSES] {
    // Class 0 = silence; 1..3 singles; 4=(0,1) 5=(0,2) 6=(1,2) — sherpa InitPowersetMapping.
    let mut m = [[0i32; NUM_SEG_SPEAKERS]; NUM_CLASSES];
    m[1] = [1, 0, 0];
    m[2] = [0, 1, 0];
    m[3] = [0, 0, 1];
    m[4] = [1, 1, 0];
    m[5] = [1, 0, 1];
    m[6] = [0, 1, 1];
    m
}

fn engine_err(message: String) -> DiarizationError {
    DiarizationError {
        code: "engine_error".to_string(),
        message,
    }
}

/// Which execution-provider mode this engine instance requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrtMode {
    Directml,
    Cpu,
}

pub struct OrtEngine {
    segmentation_model: PathBuf,
    embedding_model: PathBuf,
    mode: OrtMode,
}

impl OrtEngine {
    pub fn new(segmentation_model: PathBuf, embedding_model: PathBuf, mode: OrtMode) -> Self {
        Self {
            segmentation_model,
            embedding_model,
            mode,
        }
    }

    fn providers(&self) -> Vec<ort::execution_providers::ExecutionProviderDispatch> {
        // DirectML EP types exist when the `ort` crate is built with its
        // `directml` feature (enabled for the Windows target in Cargo.toml).
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        if self.mode == OrtMode::Directml {
            return vec![
                ort::execution_providers::DirectMLExecutionProvider::default()
                    .with_device_id(0)
                    .build(),
                CPUExecutionProvider::default().build(),
            ];
        }
        vec![CPUExecutionProvider::default().build()]
    }

    fn make_session(&self, path: &PathBuf) -> Result<Session, DiarizationError> {
        crate::ensure_onnx_runtime_available()
            .map_err(|e| engine_err(format!("ONNX Runtime unavailable: {}", e)))?;
        Session::builder()
            .map_err(|e| engine_err(format!("ORT session builder failed: {}", e)))?
            .with_execution_providers(self.providers())
            .map_err(|e| engine_err(format!("ORT execution providers failed: {}", e)))?
            .commit_from_file(path)
            .map_err(|e| {
                engine_err(format!(
                    "Failed to load ONNX model {}: {}",
                    path.display(),
                    e
                ))
            })
    }

    fn segment_chunk(
        session: &mut Session,
        samples: &[f32],
    ) -> Result<Vec<[i32; NUM_SEG_SPEAKERS]>, DiarizationError> {
        // x: [1,1,window_size]
        let view = ndarray::ArrayView3::from_shape((1usize, 1usize, samples.len()), samples)
            .map_err(|e| engine_err(format!("segmentation input shape: {}", e)))?;
        let inputs = ort::inputs!["x" => TensorRef::from_array_view(view)
            .map_err(|e| engine_err(format!("segmentation tensor: {}", e)))?];
        let outputs = session
            .run(inputs)
            .map_err(|e| engine_err(format!("segmentation run failed: {}", e)))?;
        let y = outputs
            .get("y")
            .ok_or_else(|| engine_err("segmentation output 'y' missing".into()))?
            .try_extract_array::<f32>()
            .map_err(|e| engine_err(format!("segmentation output read: {}", e)))?;
        // y: [1, T, 7] (class logits/log-probs) -> argmax -> powerset map.
        let mapping = powerset_mapping();
        let dims = y.shape();
        if dims.len() != 3 || dims[2] != NUM_CLASSES {
            return Err(engine_err(format!(
                "unexpected segmentation output shape {:?}",
                dims
            )));
        }
        let frames = dims[1];
        let mut labels = Vec::with_capacity(frames);
        for t in 0..frames {
            let mut best = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for c in 0..NUM_CLASSES {
                let v = y[[0, t, c]];
                if v > best_val {
                    best_val = v;
                    best = c;
                }
            }
            labels.push(mapping[best]);
        }
        Ok(labels)
    }

    fn run_segmentation(&self, session: &mut Session, audio: &[f32]) -> Result<Vec<Vec<[i32; NUM_SEG_SPEAKERS]>>, DiarizationError> {
        let n = audio.len();
        if n == 0 {
            return Err(engine_err("no audio samples".into()));
        }
        let mut chunks: Vec<Vec<f32>> = Vec::new();
        if n <= WINDOW_SIZE {
            let mut buf = vec![0.0f32; WINDOW_SIZE];
            buf[..n].copy_from_slice(audio);
            chunks.push(buf);
        } else {
            let num_chunks = (n - WINDOW_SIZE) / WINDOW_SHIFT + 1;
            let has_last = (n - WINDOW_SIZE) % WINDOW_SHIFT > 0;
            let mut p = 0usize;
            for _ in 0..num_chunks {
                chunks.push(audio[p..p + WINDOW_SIZE].to_vec());
                p += WINDOW_SHIFT;
            }
            if has_last {
                let mut buf = vec![0.0f32; WINDOW_SIZE];
                buf[..n - p].copy_from_slice(&audio[p..]);
                chunks.push(buf);
            }
        }
        let mut labels = Vec::with_capacity(chunks.len());
        for c in &chunks {
            labels.push(Self::segment_chunk(session, c)?);
        }
        Ok(labels)
    }

    /// Returns (embedding, fbank_time, session_run_time) for the round-11
    /// CPU-vs-inference timing breakdown logged by `diarize`.
    fn embedding(
        session: &mut Session,
        samples: &[f32],
    ) -> Result<(Option<Vec<f32>>, std::time::Duration, std::time::Duration), DiarizationError> {
        let t_fbank = std::time::Instant::now();
        let (flat, orig_frames) = fbank::embedding_features(samples);
        let fbank_time = t_fbank.elapsed();
        let zero = std::time::Duration::ZERO;
        if orig_frames == 0 {
            return Ok((None, fbank_time, zero));
        }
        let padded_frames = flat.len() / fbank::NUM_MEL_BINS;
        // Transpose [Tpad,80] -> [1,80,Tpad]
        let mut transposed = vec![0.0f32; flat.len()];
        for t in 0..padded_frames {
            for m in 0..fbank::NUM_MEL_BINS {
                transposed[m * padded_frames + t] = flat[t * fbank::NUM_MEL_BINS + m];
            }
        }
        let x = Array3::from_shape_vec((1usize, fbank::NUM_MEL_BINS, padded_frames), transposed)
            .map_err(|e| engine_err(format!("embedding input shape: {}", e)))?;
        let lens = ndarray::Array1::from_vec(vec![orig_frames as i64]);
        let inputs = ort::inputs![
            "audio_signal" => TensorRef::from_array_view(x.view())
                .map_err(|e| engine_err(format!("embedding tensor: {}", e)))?,
            "length" => TensorRef::from_array_view(lens.view())
                .map_err(|e| engine_err(format!("embedding length tensor: {}", e)))?,
        ];
        let t_run = std::time::Instant::now();
        let outputs = session
            .run(inputs)
            .map_err(|e| engine_err(format!("embedding run failed: {}", e)))?;
        let run_time = t_run.elapsed();
        let embs = outputs
            .get("embs")
            .ok_or_else(|| engine_err("embedding output 'embs' missing".into()))?
            .try_extract_array::<f32>()
            .map_err(|e| engine_err(format!("embedding output read: {}", e)))?;
        let v: Vec<f32> = embs.iter().copied().collect();
        if v.iter().any(|x| x.is_nan()) {
            return Ok((None, fbank_time, run_time));
        }
        Ok((Some(v), fbank_time, run_time))
    }
}

fn lround_div(i: usize) -> usize {
    // C++: lround((float)i * window_shift / receptive_field_shift)
    let v = (i as f32) * (WINDOW_SHIFT as f32) / (RF_SHIFT as f32);
    v.round() as usize // f32::round == round-half-away-from-zero, like lround
}

fn speakers_per_frame(labels: &[Vec<[i32; NUM_SEG_SPEAKERS]>]) -> Vec<i32> {
    let nc = labels.len();
    let total = (WINDOW_SIZE + (nc - 1) * WINDOW_SHIFT) / RF_SHIFT + 1;
    let mut count = vec![0.0f32; total];
    let mut weight = vec![0.0f32; total];
    for (i, lab) in labels.iter().enumerate() {
        let start = lround_div(i);
        for (k, row) in lab.iter().enumerate() {
            let idx = start + k;
            if idx < total {
                count[idx] += row.iter().sum::<i32>() as f32;
                weight[idx] += 1.0;
            }
        }
    }
    count
        .iter()
        .zip(weight.iter())
        .map(|(c, w)| (c / (w + 1e-12) + 0.5) as i32)
        .collect()
}

/// (chunk,speaker) pairs + their sample intervals, excluding overlap frames.
fn chunk_speaker_samples(
    labels: &[Vec<[i32; NUM_SEG_SPEAKERS]>],
) -> (Vec<(usize, usize)>, Vec<Vec<(usize, usize)>>) {
    let mut pairs = Vec::new();
    let mut samples_list: Vec<Vec<(usize, usize)>> = Vec::new();
    for (ci, lab) in labels.iter().enumerate() {
        let nf = lab.len();
        let offset = ci * WINDOW_SHIFT;
        for spk in 0..NUM_SEG_SPEAKERS {
            // overlap-excluded activity for this speaker
            let active: Vec<bool> = lab
                .iter()
                .map(|row| row[spk] != 0 && row.iter().sum::<i32>() < 2)
                .collect();
            if active.iter().filter(|&&a| a).count() < 10 {
                continue;
            }
            let mut ivs: Vec<(usize, usize)> = Vec::new();
            let mut is_active = false;
            let mut start_idx = 0usize;
            for (k, &a) in active.iter().enumerate() {
                if a && !is_active {
                    is_active = true;
                    start_idx = k;
                } else if !a && is_active {
                    is_active = false;
                    ivs.push((
                        (start_idx as f32 / nf as f32 * WINDOW_SIZE as f32) as usize + offset,
                        (k as f32 / nf as f32 * WINDOW_SIZE as f32) as usize + offset,
                    ));
                }
            }
            if is_active {
                ivs.push((
                    (start_idx as f32 / nf as f32 * WINDOW_SIZE as f32) as usize + offset,
                    ((nf - 1) as f32 / nf as f32 * WINDOW_SIZE as f32) as usize + offset,
                ));
            }
            pairs.push((ci, spk));
            samples_list.push(ivs);
        }
    }
    (pairs, samples_list)
}

fn merge_segments(segs: &mut Vec<(f32, f32, usize)>, min_off: f32) {
    // segs sorted by start for one speaker; C++ merge: end + gap >= next.start
    let mut out: Vec<(f32, f32, usize)> = Vec::with_capacity(segs.len());
    for s in segs.drain(..) {
        if let Some(last) = out.last_mut() {
            if last.2 == s.2 && last.1 + min_off >= s.0 {
                last.1 = last.1.max(s.1);
                continue;
            }
        }
        out.push(s);
    }
    *segs = out;
}

fn result_from_final(
    final_labels: &[Vec<i32>],
    num_clusters: usize,
) -> Vec<DiarSpan> {
    // final_labels: [num_frames][num_clusters] 0/1
    let scale = RF_SHIFT as f32 / fbank::SAMPLE_RATE as f32;
    let offset = 0.5 * RF_SIZE as f32 / fbank::SAMPLE_RATE as f32;
    let mut spans: Vec<DiarSpan> = Vec::new();
    for c in 0..num_clusters {
        let mut runs: Vec<(f32, f32, usize)> = Vec::new();
        let mut is_active = false;
        let mut start_idx = 0usize;
        for (idx, row) in final_labels.iter().enumerate() {
            let v = row.get(c).copied().unwrap_or(0) > 0;
            if v && !is_active {
                is_active = true;
                start_idx = idx;
            } else if !v && is_active {
                is_active = false;
                runs.push((start_idx as f32 * scale + offset, idx as f32 * scale + offset, c));
            }
        }
        if is_active {
            let last = final_labels.len().saturating_sub(1);
            runs.push((
                start_idx as f32 * scale + offset,
                last as f32 * scale + offset,
                c,
            ));
        }
        merge_segments(&mut runs, MIN_DURATION_OFF);
        for (s, e, spk) in runs {
            if e - s > MIN_DURATION_ON {
                spans.push(DiarSpan {
                    start: s as f64,
                    end: e as f64,
                    speaker_id: spk as u32,
                });
            }
        }
    }
    spans.sort_by(|a, b| {
        a.start
            .partial_cmp(&b.start)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    spans
}

impl DiarizationEngine for OrtEngine {
    fn diarize(
        &self,
        samples_16k_mono: &[f32],
        options: &DiarizeOptions,
    ) -> Result<DiarizationOutcome, DiarizationError> {
        let mut seg_session = self.make_session(&self.segmentation_model)?;
        let mut emb_session = self.make_session(&self.embedding_model)?;

        let t_seg = std::time::Instant::now();
        let labels = self.run_segmentation(&mut seg_session, samples_16k_mono)?;
        let seg_time = t_seg.elapsed();
        let seg_chunks = labels.len();
        if labels.is_empty() {
            return Err(engine_err("segmentation produced no chunks".into()));
        }
        let spf = speakers_per_frame(&labels);
        if spf.iter().max().copied().unwrap_or(0) == 0 {
            return Err(engine_err("no speakers found in the audio".into()));
        }

        // Clustering actually used (round 16); spherevbx only via explicit flag.
        let mut clustering_used: &str = "hac";
        if options.clustering_engine == super::engine::ClusteringEngine::SphereVbx {
            clustering_used = "hac-fallback";
        }
        // Single-chunk special case (C++ HandleOneChunkSpecialCase): no
        // embedding/clustering; columns are the segmentation speakers.
        let spans: Vec<DiarSpan> = if labels.len() == 1 {
            let mut rows: Vec<Vec<i32>> =
                labels[0].iter().map(|r| r.to_vec()).collect();
            let n = samples_16k_mono.len();
            if n > WINDOW_SIZE {
                let keep = (n / RF_SHIFT).min(rows.len());
                rows.truncate(keep);
            }
            result_from_final(&rows, NUM_SEG_SPEAKERS)
        } else {
            let (pairs, samples_list) = chunk_speaker_samples(&labels);

            // Embeddings per (chunk, speaker)
            let mut embs: Vec<Vec<f32>> = Vec::new();
            let mut keep_pairs: Vec<(usize, usize)> = Vec::new();
            let mut keep_samples: Vec<Vec<(usize, usize)>> = Vec::new();
            // Round-11 timing breakdown (one info line per run): fbank is
            // pure-Rust CPU work per embedding, session runs may be DML.
            let mut fbank_time = std::time::Duration::ZERO;
            let mut emb_run_time = std::time::Duration::ZERO;
            let mut emb_runs: usize = 0;
            for (pair, ivs) in pairs.iter().zip(samples_list.iter()) {
                let mut concat: Vec<f32> = Vec::new();
                for &(s, e) in ivs {
                    let end = e.min(samples_16k_mono.len());
                    if end > s {
                        concat.extend_from_slice(&samples_16k_mono[s..end]);
                    }
                }
                if concat.is_empty() {
                    continue;
                }
                let (emb, fb_t, run_t) = Self::embedding(&mut emb_session, &concat)?;
                fbank_time += fb_t;
                emb_run_time += run_t;
                emb_runs += 1;
                match emb {
                    Some(v) => {
                        embs.push(v);
                        keep_pairs.push(*pair);
                        keep_samples.push(ivs.clone());
                    }
                    None => continue,
                }
            }
            let timing_line = format!(
                "mode={:?} audio_s={:.1} seg_chunks={} seg_s={:.2} emb_candidates={} emb_runs={} fbank_s={:.2} emb_session_s={:.2}",
                self.mode,
                samples_16k_mono.len() as f64 / fbank::SAMPLE_RATE as f64,
                seg_chunks,
                seg_time.as_secs_f64(),
                pairs.len(),
                emb_runs,
                fbank_time.as_secs_f64(),
                emb_run_time.as_secs_f64(),
            );
            log::info!("ort diarization timing {}", timing_line);
            // Also stderr: visible in `cargo test -- --nocapture` runs where
            // no log backend is initialized (one line per run).
            eprintln!("ort diarization timing {}", timing_line);
            if embs.is_empty() {
                return Err(engine_err("no valid speaker embeddings".into()));
            }

            // min_active_ratio keep-filter + centroid assignment (C++ ClusterEmbeddings)
            let min_samples = (MIN_ACTIVE_RATIO * WINDOW_SIZE as f32) as usize;
            let totals: Vec<usize> = keep_samples
                .iter()
                .map(|ivs| {
                    ivs.iter()
                        .map(|&(s, e)| {
                            let end = e.min(samples_16k_mono.len());
                            end.saturating_sub(s)
                        })
                        .sum()
                })
                .collect();
            let keep_idx: Vec<usize> = (0..embs.len())
                .filter(|&i| totals[i] >= min_samples)
                .collect();
            let threshold_clusters = options.num_speakers.map(|n| n as i32).unwrap_or(-1);
            let num_opt = options.num_speakers;
            let mut cluster_labels: Vec<u32> =
                if keep_idx.len() == embs.len()
                    || keep_idx.len() <= (threshold_clusters.max(2) as usize)
                {
                    cluster_embeddings(&embs, num_opt, options.cluster_threshold)
                } else {
                    let kept_embs: Vec<Vec<f32>> =
                        keep_idx.iter().map(|&i| embs[i].clone()).collect();
                    let kept_labels =
                        cluster_embeddings(&kept_embs, num_opt, options.cluster_threshold);
                    let ncl = kept_labels.iter().max().copied().unwrap_or(0) as usize + 1;
                    let dim = embs[0].len();
                    let mut sums = vec![vec![0.0f32; dim]; ncl];
                    for (li, &ki) in kept_labels.iter().zip(keep_idx.iter()) {
                        for d in 0..dim {
                            sums[*li as usize][d] += embs[ki][d];
                        }
                    }
                    let norm_sums: Vec<Vec<f32>> = sums
                        .iter()
                        .map(|s| {
                            let nrm = s.iter().map(|x| x * x).sum::<f32>().sqrt();
                            if nrm == 0.0 { s.clone() } else { s.iter().map(|x| x / nrm).collect() }
                        })
                        .collect();
                    let mut labels = vec![0u32; embs.len()];
                    for (i, e) in embs.iter().enumerate() {
                        let en: f32 = e.iter().map(|x| x * x).sum::<f32>().sqrt();
                        let mut best = 0usize;
                        let mut best_sim = f32::NEG_INFINITY;
                        for c in 0..ncl {
                            let sim: f32 = e
                                .iter()
                                .zip(norm_sums[c].iter())
                                .map(|(a, b)| a * b)
                                .sum::<f32>()
                                / en.max(1e-12);
                            if sim > best_sim {
                                best_sim = sim;
                                best = c;
                            }
                        }
                        labels[i] = best as u32;
                    }
                    for (li, &ki) in kept_labels.iter().zip(keep_idx.iter()) {
                        labels[ki] = *li;
                    }
                    labels
                };

            // Round 16: optional MS-SphereVBx-PF refinement (explicit flag only).
            // Init = HAC labels above; on any failure keep HAC (hac-fallback).
            if options.clustering_engine == super::engine::ClusteringEngine::SphereVbx {
                let weights: Vec<f64> = totals
                    .iter()
                    .map(|&t| super::spherevbx::reliability_weight(t as f64 / fbank::SAMPLE_RATE as f64))
                    .collect();
                let chunk_ids: Vec<usize> = keep_pairs.iter().map(|p| p.0).collect();
                match super::spherevbx::ms_spherevbx(&embs, &weights, &chunk_ids, &cluster_labels) {
                    Some(ms_labels) if ms_labels.len() == embs.len() => {
                        cluster_labels = ms_labels;
                        clustering_used = "spherevbx-ms";
                    }
                    _ => {
                        log::warn!("spherevbx-ms clustering failed, falling back to HAC labels");
                    }
                }
            }

            if cluster_labels.is_empty() {
                return Err(engine_err("clustering produced no labels".into()));
            }
            let n_clusters = cluster_labels.iter().max().copied().unwrap_or(0) as usize + 1;
            let mapping: HashMap<(usize, usize), usize> = keep_pairs
                .iter()
                .zip(cluster_labels.iter())
                .map(|(p, c)| (*p, *c as usize))
                .collect();

            // Relabel + speaker count per frame (per cluster)
            let nc = labels.len();
            let total_frames = (WINDOW_SIZE + (nc - 1) * WINDOW_SHIFT) / RF_SHIFT + 1;
            let mut count = vec![vec![0i32; n_clusters]; total_frames];
            for (ci, lab) in labels.iter().enumerate() {
                let start = lround_div(ci);
                for spk in 0..NUM_SEG_SPEAKERS {
                    if let Some(&cluster) = mapping.get(&(ci, spk)) {
                        for (k, row) in lab.iter().enumerate() {
                            if row[spk] == 1 {
                                let idx = start + k;
                                if idx < total_frames {
                                    count[idx][cluster] += 1;
                                }
                            }
                        }
                    }
                }
            }
            // Truncate final partial-chunk frames like ComputeSpeakerCount.
            let n_samples = samples_16k_mono.len();
            let has_last = n_samples > WINDOW_SIZE
                && (n_samples - WINDOW_SIZE) % WINDOW_SHIFT > 0;
            let rows_keep = if has_last {
                (n_samples / RF_SHIFT).min(total_frames - 1) + 1
            } else {
                total_frames
            };
            count.truncate(rows_keep);

            // Finalize: top-k clusters per frame, k = speakers_per_frame.
            let mut final_labels = vec![vec![0i32; n_clusters]; rows_keep];
            for i in 0..rows_keep {
                let k = spf.get(i).copied().unwrap_or(0) as usize;
                if k == 0 {
                    continue;
                }
                let mut idx: Vec<usize> = (0..n_clusters).collect();
                idx.sort_by(|&a, &b| {
                    count[i][b]
                        .cmp(&count[i][a])
                        .then_with(|| a.cmp(&b))
                });
                for &c in idx.iter().take(k) {
                    final_labels[i][c] = 1;
                }
            }
            result_from_final(&final_labels, n_clusters)
        };

        let (provider_used, gpu_effective) = match self.mode {
            OrtMode::Directml => ("directml-gpu".to_string(), true),
            OrtMode::Cpu => ("cpu-ort".to_string(), false),
        };
        let provider_requested = provider_used.clone();
        Ok(DiarizationOutcome {
            spans,
            provider_used,
            provider_requested,
            gpu_effective,
            clustering_used: clustering_used.to_string(),
        })
    }
}
