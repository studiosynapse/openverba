//! Opt-in "diarize before transcription" slice building for batch
//! import/retranscription (round 18). Pure interval logic, no engine calls:
//! the caller runs the existing diarization engine on the full buffer and
//! passes its spans here.
//!
//! Slice rules (declared in FORK_NOTES §25):
//! - boundaries = union of VAD interval edges and diarization span edges;
//!   each elementary interval inside VAD speech is labeled by the speaker
//!   with the largest total overlap inside it (dominant speaker; ties to
//!   the lowest speaker id), or None when no diarization span overlaps
//!   (diarization miss over VAD speech). Audio is never duplicated.
//! - adjacent elementary intervals with the same label (including None)
//!   and contiguous timestamps merge into one slice;
//! - slices shorter than 300 ms merge into the previous slice (previous
//!   speaker wins; first slice merges into the next), shortest first,
//!   repeatedly — avoids ASR-useless fragments at micro-boundaries.

use crate::diarization::overlap::DiarSpan;
use std::collections::BTreeMap;

pub const MIN_SLICE_S: f64 = 0.3;

#[derive(Debug, Clone, PartialEq)]
pub struct BatchSlice {
    pub start_s: f64,
    pub end_s: f64,
    pub speaker: Option<String>,
}

fn speaker_key(id: u32) -> String {
    format!("speaker_{:02}", id)
}

pub fn build_slices(vad: &[(f64, f64)], spans: &[DiarSpan]) -> Vec<BatchSlice> {
    // boundary set: union of VAD edges and span edges (deterministic order)
    let mut bounds: Vec<f64> = Vec::new();
    for &(s, e) in vad {
        bounds.push(s.max(0.0));
        bounds.push(e.max(0.0));
    }
    for sp in spans {
        bounds.push(sp.start.max(0.0));
        bounds.push(sp.end.max(0.0));
    }
    bounds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    bounds.dedup_by(|a, b| (*a - *b).abs() < 1e-9);

    let mut slices: Vec<BatchSlice> = Vec::new();
    for w in bounds.windows(2) {
        let (start, end) = (w[0], w[1]);
        if end - start < 1e-9 {
            continue;
        }
        let mid = 0.5 * (start + end);
        let in_vad = vad.iter().any(|&(s, e)| mid >= s && mid < e);
        if !in_vad {
            continue;
        }
        // dominant speaker by total overlap inside this elementary interval
        let mut overlaps: BTreeMap<u32, f64> = BTreeMap::new();
        for sp in spans {
            let ov = (end.min(sp.end) - start.max(sp.start)).max(0.0);
            if ov > 0.0 {
                *overlaps.entry(sp.speaker_id).or_insert(0.0) += ov;
            }
        }
        let speaker = overlaps
            .iter()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap().then(b.0.cmp(a.0)))
            .filter(|(_, ov)| **ov > 0.0)
            .map(|(id, _)| speaker_key(*id));
        // merge adjacent same-label contiguous intervals
        if let Some(last) = slices.last_mut() {
            if last.speaker == speaker && (start - last.end_s).abs() < 1e-9 {
                last.end_s = end;
                continue;
            }
        }
        slices.push(BatchSlice { start_s: start, end_s: end, speaker });
    }

    // short-slice absorption (shortest first, into previous; first into next)
    while slices.len() > 1 {
        let mut shortest: Option<usize> = None;
        let mut shortest_dur = MIN_SLICE_S;
        for (i, s) in slices.iter().enumerate() {
            let d = s.end_s - s.start_s;
            if d < shortest_dur {
                shortest_dur = d;
                shortest = Some(i);
            }
        }
        let Some(idx) = shortest else { break };
        if idx > 0 {
            let end = slices[idx].end_s;
            slices[idx - 1].end_s = end;
            slices.remove(idx);
        } else {
            let start = slices[idx].start_s;
            slices[idx + 1].start_s = start;
            slices.remove(idx);
        }
    }
    // absorption may have created new same-speaker adjacencies: merge once more
    let mut merged: Vec<BatchSlice> = Vec::with_capacity(slices.len());
    for s in slices {
        if let Some(last) = merged.last_mut() {
            let last: &mut BatchSlice = last;
            if last.speaker == s.speaker && (s.start_s - last.end_s).abs() < 1e-9 {
                last.end_s = s.end_s;
                continue;
            }
        }
        merged.push(s);
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(start: f64, end: f64, id: u32) -> DiarSpan {
        DiarSpan { start, end, speaker_id: id }
    }

    #[test]
    fn single_speaker_split_at_span_boundary() {
        let vad = vec![(0.0, 10.0)];
        let spans = vec![span(0.0, 4.0, 0), span(4.0, 10.0, 1)];
        let slices = build_slices(&vad, &spans);
        assert_eq!(slices.len(), 2);
        assert_eq!(slices[0].speaker.as_deref(), Some("speaker_00"));
        assert_eq!(slices[1].speaker.as_deref(), Some("speaker_01"));
        assert_eq!(slices[0].end_s, 4.0);
    }

    #[test]
    fn overlap_dominant_speaker_wins_no_duplication() {
        let vad = vec![(0.0, 10.0)];
        // speaker 0 covers 0-7, speaker 1 covers 5-10: elementary 5-7 has both,
        // dominant = tie overlap 2s each -> lowest id (0) by declared rule.
        let spans = vec![span(0.0, 7.0, 0), span(5.0, 10.0, 1)];
        let slices = build_slices(&vad, &spans);
        let total: f64 = slices.iter().map(|s| s.end_s - s.start_s).sum();
        assert!((total - 10.0).abs() < 1e-9, "audio must not be duplicated or dropped: {total}");
        assert_eq!(slices[0].speaker.as_deref(), Some("speaker_00"));
        assert_eq!(slices[1].speaker.as_deref(), Some("speaker_01"));
        // boundary at 7 (end of speaker 0), so slice0 = 0-7 dominant 0
        assert_eq!(slices[0].end_s, 7.0);
    }

    #[test]
    fn vad_speech_without_span_is_none() {
        let vad = vec![(0.0, 3.0), (5.0, 8.0)];
        let spans = vec![span(0.0, 3.0, 2)];
        let slices = build_slices(&vad, &spans);
        assert_eq!(slices.len(), 2);
        assert_eq!(slices[0].speaker.as_deref(), Some("speaker_02"));
        assert_eq!(slices[1].speaker, None);
    }

    #[test]
    fn short_slice_absorbed_into_previous() {
        let vad = vec![(0.0, 10.0)];
        // tiny speaker_01 blip of 0.1s at 5.0-5.1 must be absorbed into prev
        let spans = vec![span(0.0, 5.0, 0), span(5.0, 5.1, 1), span(5.1, 10.0, 0)];
        let slices = build_slices(&vad, &spans);
        assert_eq!(slices.len(), 1);
        assert_eq!(slices[0].speaker.as_deref(), Some("speaker_00"));
        assert_eq!(slices[0].end_s, 10.0);
    }

    #[test]
    fn adjacent_same_speaker_merges_across_span_edges() {
        // (kept at end of unit tests; benchmark harness below)
        let vad = vec![(1.0, 9.0)];
        let spans = vec![span(1.0, 4.0, 0), span(4.0, 6.0, 0), span(6.0, 9.0, 0)];
        let slices = build_slices(&vad, &spans);
        assert_eq!(slices.len(), 1);
        assert_eq!(slices[0].start_s, 1.0);
        assert_eq!(slices[0].end_s, 9.0);
    }
}

#[cfg(test)]
mod bench_tests {
    //! Round-18 acceptance harness (ignored, run explicitly): baseline VAD->ASR
    //! (+ post-hoc majority assignment) vs diarize-first slices->ASR on the
    //! public synthetic benchmarks B and long6, Parakeet ASR, ort-CPU HAC@0.9
    //! diarization. Metrics vs GT turns: mixed rows (>=20% of row GT speech for
    //  2+ speakers), purity (assigned label == GT majority), coverage (GT speech
    //! seconds intersected by rows), word count, simplified DER (10 ms frames,
    //! ±250 ms collar, many-to-one assignment, first-match pred).
    use super::*;
    use crate::audio::common::split_segment_at_silence;
    use crate::audio::decoder::decode_audio_file;
    use crate::audio::vad::{get_speech_chunks_with_progress, SpeechSegment};
    use crate::diarization::engine::{DiarizeOptions, DiarizationEngine};
    use crate::diarization::ort_engine::{OrtEngine, OrtMode};
    use std::collections::{HashMap, HashSet};
    use std::path::PathBuf;

    type Row = (f64, f64, Option<u32>, String); // start_s, end_s, speaker_id, text

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn load_gt(path: &PathBuf) -> Vec<(f64, f64, i64)> {
        let text = std::fs::read_to_string(path).expect("read GT");
        let v: serde_json::Value = serde_json::from_str(&text).expect("parse GT");
        v["turns"].as_array().expect("turns").iter().map(|t| {
            (t["start"].as_f64().unwrap(), t["end"].as_f64().unwrap(), t["speaker"].as_i64().unwrap())
        }).collect()
    }

    fn gt_overlaps(gt: &[(f64, f64, i64)], start: f64, end: f64) -> HashMap<i64, f64> {
        let mut m: HashMap<i64, f64> = HashMap::new();
        for (gs, ge, spk) in gt {
            let ov = (end.min(*ge) - start.max(*gs)).max(0.0);
            if ov > 0.0 {
                *m.entry(*spk).or_insert(0.0) += ov;
            }
        }
        m
    }

    fn metrics(rows: &[Row], gt: &[(f64, f64, i64)]) -> (usize, f64, f64, f64, f64, usize, usize, f64) {
        // (mixed_rows, mixed_time_pct, purity_rows_pct, purity_time_pct, coverage_s, words, distinct_labels)
        let mut mixed_rows = 0usize;
        let mut mixed_dur = 0.0;
        let mut total_dur = 0.0;
        let mut pure_rows = 0usize;
        let mut pure_dur = 0.0;
        let mut speech_rows = 0usize;
        let mut speech_dur = 0.0;
        let mut coverage = 0.0;
        let mut words = 0usize;
        let mut labels: HashSet<u32> = HashSet::new();
        let mut row_info: Vec<(f64, Option<u32>, Option<(i64, f64)>)> = Vec::new();
        for (s, e, label, text) in rows {
            words += text.split_whitespace().count();
            if let Some(l) = label {
                labels.insert(*l);
            }
            let ov = gt_overlaps(gt, *s, *e);
            let gt_total: f64 = ov.values().sum();
            if gt_total <= 0.0 {
                continue;
            }
            speech_rows += 1;
            speech_dur += e - s;
            coverage += gt_total.min(e - s);
            let mut sorted: Vec<f64> = ov.values().copied().collect();
            sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let second_share = if sorted.len() > 1 { sorted[1] / gt_total } else { 0.0 };
            if second_share >= 0.20 {
                mixed_rows += 1;
                mixed_dur += e - s;
            }
            total_dur += e - s;
            let majority = ov.iter().max_by(|a, b| a.1.partial_cmp(b.1).unwrap().then(b.0.cmp(a.0))).map(|(k, v)| (*k, *v));
            row_info.push((e - s, *label, majority));
        }
        // purity via global many-to-one majority mapping (label spaces differ:
        // diarization cluster ids are 0-based, GT speaker ids scenario-based)
        let mut votes: HashMap<u32, HashMap<i64, f64>> = HashMap::new();
        for (_, label, majority) in &row_info {
            if let (Some(l), Some((maj, ov_s))) = (label, majority) {
                *votes.entry(*l).or_default().entry(*maj).or_insert(0.0) += ov_s;
            }
        }
        let mut assign: HashMap<u32, i64> = HashMap::new();
        for (l, per_gt) in &votes {
            if let Some((g, _)) = per_gt.iter().max_by(|a, b| a.1.partial_cmp(b.1).unwrap().then(b.0.cmp(a.0))) {
                assign.insert(*l, *g);
            }
        }
        for (dur, label, majority) in &row_info {
            if let (Some(l), Some((maj, _))) = (label, majority) {
                if assign.get(l) == Some(maj) {
                    pure_rows += 1;
                    pure_dur += dur;
                }
            }
        }
        let mixed_pct = if speech_rows > 0 { mixed_rows as f64 / speech_rows as f64 * 100.0 } else { 0.0 };
        let mixed_time_pct = if total_dur > 0.0 { mixed_dur / total_dur * 100.0 } else { 0.0 };
        let pur_rows = if speech_rows > 0 { pure_rows as f64 / speech_rows as f64 * 100.0 } else { 0.0 };
        let pur_time = if speech_dur > 0.0 { pure_dur / speech_dur * 100.0 } else { 0.0 };
        (mixed_rows, mixed_pct, pur_rows, pur_time, coverage, words, labels.len(), mixed_time_pct)
    }

    fn der_simplified(gt: &[(f64, f64, i64)], rows: &[Row], duration: f64) -> f64 {
        let frame = 0.01;
        let mut frames: Vec<(i64, Option<u32>)> = Vec::new();
        let mut t = frame / 2.0;
        while t < duration {
            let collar = gt.iter().any(|(s, e, _)| (t - *s).abs() <= 0.25 || (t - *e).abs() <= 0.25);
            if !collar {
                if let Some(g) = gt.iter().find(|(s, e, _)| t >= *s && t < *e) {
                    let p = rows.iter().find(|(s, e, _, _)| t >= *s && t < *e).and_then(|r| r.2);
                    frames.push((g.2, p));
                }
            }
            t += frame;
        }
        let mut votes: HashMap<(u32, i64), usize> = HashMap::new();
        for (g, p) in &frames {
            if let Some(p) = p {
                *votes.entry((*p, *g)).or_insert(0) += 1;
            }
        }
        let mut assign: HashMap<u32, i64> = HashMap::new();
        let preds: HashSet<u32> = frames.iter().filter_map(|(_, p)| *p).collect();
        for p in &preds {
            let mut best: Option<(i64, usize)> = None;
            for (g, _) in gt.iter().map(|x| (x.2, ())) {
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
        let wrong = frames.iter().filter(|(g, p)| match p {
            Some(pp) => assign.get(pp) != Some(g),
            None => true,
        }).count();
        if frames.is_empty() { 1.0 } else { wrong as f64 / frames.len() as f64 }
    }

    async fn load_parakeet() -> Option<std::sync::Arc<crate::parakeet_engine::ParakeetEngine>> {
        let appdata = std::env::var("APPDATA").ok()?;
        let models_root = PathBuf::from(appdata).join("com.meetily.ai").join("models");
        let engine = crate::parakeet_engine::ParakeetEngine::new_with_models_dir(Some(models_root)).ok()?;
        let models = engine.discover_models().await.ok()?;
        let model = models.iter().find(|m| m.name.contains("v3")).or_else(|| models.first())?;
        engine.load_model(&model.name).await.ok()?;
        Some(std::sync::Arc::new(engine))
    }

    async fn run_dataset(name: &str, wav_rel: &str, gt_rel: &str) {
        let root = repo_root();
        let wav = root.join(wav_rel);
        let gt_path = root.join(gt_rel);
        let seg_model = root.join("spikes/diarization/models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx");
        let emb_model = root.join("spikes/model-test-it/models/nemo_en_titanet_small.onnx");
        if !wav.exists() || !gt_path.exists() || !seg_model.exists() || !emb_model.exists() {
            eprintln!("BENCH {}: skipped (missing bench files)", name);
            return;
        }
        let Some(parakeet) = load_parakeet().await else {
            eprintln!("BENCH {}: skipped (parakeet model not found)", name);
            return;
        };
        let decoded = decode_audio_file(&wav).expect("decode");
        let samples = decoded.to_whisper_format();
        let duration = samples.len() as f64 / 16000.0;
        let gt = load_gt(&gt_path);

        let t_vad = std::time::Instant::now();
        let vad_segments = get_speech_chunks_with_progress(&samples, 2000, |_, _| true).expect("vad");
        let vad_s = t_vad.elapsed().as_secs_f64();

        let t_diar = std::time::Instant::now();
        let engine = OrtEngine::new(seg_model, emb_model, OrtMode::Cpu);
        let outcome = engine.diarize(&samples, &DiarizeOptions::default()).expect("diarize");
        let diar_s = t_diar.elapsed().as_secs_f64();
        let spans = outcome.spans.clone();

        const MAX_SAMPLES: usize = 25 * 16000;
        // baseline: VAD segments split at 25s, transcribed, label = majority diar overlap (post-hoc)
        let t_asr_base = std::time::Instant::now();
        let mut base_rows: Vec<Row> = Vec::new();
        for seg in &vad_segments {
            let pieces: Vec<SpeechSegment> = if seg.samples.len() > MAX_SAMPLES {
                split_segment_at_silence(seg, MAX_SAMPLES)
            } else {
                vec![seg.clone()]
            };
            for piece in pieces {
                if piece.samples.len() < 1600 { continue; }
                let text = parakeet.transcribe_audio(piece.samples.clone()).await.unwrap_or_default();
                if text.trim().is_empty() { continue; }
                let (s, e) = (piece.start_timestamp_ms / 1000.0, piece.end_timestamp_ms / 1000.0);
                let mut ov: HashMap<u32, f64> = HashMap::new();
                for sp in &spans {
                    let o = (e.min(sp.end) - s.max(sp.start)).max(0.0);
                    if o > 0.0 { *ov.entry(sp.speaker_id).or_insert(0.0) += o; }
                }
                let label = ov.iter().max_by(|a, b| a.1.partial_cmp(b.1).unwrap().then(b.0.cmp(a.0))).map(|(k, _)| *k);
                base_rows.push((s, e, label, text));
            }
        }
        let asr_base_s = t_asr_base.elapsed().as_secs_f64();

        // new: homogeneous slices transcribed with assigned label
        let t_asr_new = std::time::Instant::now();
        let vad_intervals: Vec<(f64, f64)> = vad_segments.iter()
            .map(|s| (s.start_timestamp_ms / 1000.0, s.end_timestamp_ms / 1000.0)).collect();
        let slices = build_slices(&vad_intervals, &spans);
        let mut new_rows: Vec<Row> = Vec::new();
        for slice in &slices {
            let ss = ((slice.start_s * 16000.0).round() as usize).min(samples.len());
            let ee = ((slice.end_s * 16000.0).round() as usize).min(samples.len());
            if ee <= ss { continue; }
            let seg = SpeechSegment {
                samples: samples[ss..ee].to_vec(),
                start_timestamp_ms: slice.start_s * 1000.0,
                end_timestamp_ms: slice.end_s * 1000.0,
                confidence: 0.0,
            };
            let pieces: Vec<SpeechSegment> = if seg.samples.len() > MAX_SAMPLES {
                split_segment_at_silence(&seg, MAX_SAMPLES)
            } else {
                vec![seg]
            };
            let label_id = slice.speaker.as_deref()
                .and_then(|k| k.strip_prefix("speaker_"))
                .and_then(|n| n.parse::<u32>().ok());
            for piece in pieces {
                if piece.samples.len() < 1600 { continue; }
                let text = parakeet.transcribe_audio(piece.samples.clone()).await.unwrap_or_default();
                if text.trim().is_empty() { continue; }
                new_rows.push((piece.start_timestamp_ms / 1000.0, piece.end_timestamp_ms / 1000.0, label_id, text));
            }
        }
        let asr_new_s = t_asr_new.elapsed().as_secs_f64();

        let (bm, bmp, bpr, bpt, bcov, bwords, bdet, bmt) = metrics(&base_rows, &gt);
        let (nm, nmp, npr, npt, ncov, nwords, ndet, nmt) = metrics(&new_rows, &gt);
        let bder = der_simplified(&gt, &base_rows, duration) * 100.0;
        let nder = der_simplified(&gt, &new_rows, duration) * 100.0;
        eprintln!(
            "BENCH {}: vad={:.1}s diar={:.1}s | base rows={} mixed={} ({:.1}%, time {:.1}%) purity={:.1}%/t{:.1}% cov={:.1}s words={} det={} DER={:.2}% RTF={:.3}",
            name, vad_s, diar_s, base_rows.len(), bm, bmp, bmt, bpr, bpt, bcov, bwords, bdet, bder,
            (vad_s + asr_base_s) / duration
        );
        eprintln!(
            "BENCH {}: NEW rows={} mixed={} ({:.1}%, time {:.1}%) purity={:.1}%/t{:.1}% cov={:.1}s words={} det={} DER={:.2}% RTF={:.3} slices={}",
            name, new_rows.len(), nm, nmp, nmt, npr, npt, ncov, nwords, ndet, nder,
            (vad_s + diar_s + asr_new_s) / duration, slices.len()
        );
    }

    #[tokio::test]
    #[ignore = "round-18 bench B (parakeet+diarization), run explicitly with ORT 1.22 DLLs"]
    async fn bench_diarize_first_b() {
        run_dataset("B_it3", "spikes/model-test-it/audio/B_it3.wav",
                    "spikes/model-test-it/ground-truth/B_it3.json").await;
    }

    #[tokio::test]
    #[ignore = "round-18 bench long6 (parakeet+diarization), run explicitly with ORT 1.22 DLLs"]
    async fn bench_diarize_first_long6() {
        run_dataset("long6", "spikes/diarization-bench/audio/long6.wav",
                    "spikes/diarization-bench/ground-truth/long6.json").await;
    }
}
