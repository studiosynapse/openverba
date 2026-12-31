//! Pure speaker-assignment logic: maximum temporal overlap between transcript
//! segments and diarization segments.
//!
//! Port of the tested Python spike `spikes/diarization/overlap.py` (round 2).
//! Rule (identical to Python):
//! - speaker = diarization segment with maximum overlap;
//! - tie-break: (1) larger overlap, (2) earlier diarization start, (3) lower speaker id;
//! - no overlap -> `speaker: None` (unknown), never an invented default;
//! - invalid spans (`end <= start`) are rejected with an error.

/// A diarization segment: who speaks, between `start` and `end` (seconds).
#[derive(Debug, Clone, PartialEq)]
pub struct DiarSpan {
    pub start: f64,
    pub end: f64,
    pub speaker_id: u32,
}

/// A transcript segment span to label.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptSpan {
    pub id: String,
    pub start: f64,
    pub end: f64,
}

/// Assignment result for one transcript segment.
#[derive(Debug, Clone, PartialEq)]
pub struct Assignment {
    /// Stored label, e.g. `speaker_00` (same format as the Python spike).
    pub speaker: Option<String>,
    pub overlap_seconds: f64,
    pub overlap_ratio: f64,
}

fn validate(start: f64, end: f64, kind: &str) -> Result<(), String> {
    if end <= start {
        return Err(format!(
            "{} segment has end ({}) <= start ({})",
            kind, end, start
        ));
    }
    Ok(())
}

pub fn overlap_seconds(a_start: f64, a_end: f64, b_start: f64, b_end: f64) -> f64 {
    (a_end.min(b_end) - a_start.max(b_start)).max(0.0)
}

/// Label stored in the `speaker` column for a diarization speaker id.
pub fn speaker_label(speaker_id: u32) -> String {
    format!("speaker_{:02}", speaker_id)
}

/// Assign a speaker to one transcript span. Mirrors `assign_speakers` for a
/// single segment in the Python spike.
pub fn assign_speaker(span: &TranscriptSpan, diar: &[DiarSpan]) -> Result<Assignment, String> {
    validate(span.start, span.end, "transcript")?;
    for d in diar {
        validate(d.start, d.end, "diarization")?;
    }

    // Best key: (overlap, -start, -speaker_id), maximized — same as Python.
    let mut best: Option<(f64, f64, i64, &DiarSpan)> = None;
    for d in diar {
        let ov = overlap_seconds(span.start, span.end, d.start, d.end);
        if ov <= 0.0 {
            continue;
        }
        let key = (ov, -d.start, -(d.speaker_id as i64));
        let is_better = match &best {
            None => true,
            Some(b) => (key.0, key.1, key.2) > (b.0, b.1, b.2),
        };
        if is_better {
            best = Some((key.0, key.1, key.2, d));
        }
    }

    let duration = span.end - span.start;
    Ok(match best {
        None => Assignment {
            speaker: None,
            overlap_seconds: 0.0,
            overlap_ratio: 0.0,
        },
        Some((ov, _, _, d)) => Assignment {
            speaker: Some(speaker_label(d.speaker_id)),
            overlap_seconds: ov,
            overlap_ratio: ov / duration,
        },
    })
}

/// Assign speakers to all transcript spans, preserving input order.
pub fn assign_all(
    spans: &[TranscriptSpan],
    diar: &[DiarSpan],
) -> Result<Vec<Assignment>, String> {
    spans.iter().map(|s| assign_speaker(s, diar)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diar() -> Vec<DiarSpan> {
        vec![
            DiarSpan { start: 0.0, end: 5.0, speaker_id: 0 },
            DiarSpan { start: 5.0, end: 10.0, speaker_id: 1 },
            DiarSpan { start: 12.0, end: 15.0, speaker_id: 0 },
        ]
    }

    fn span(start: f64, end: f64) -> TranscriptSpan {
        TranscriptSpan { id: "t".into(), start, end }
    }

    // Equivalent to Python test_overlap_parziale_prevale: 1.0s vs 1.0s tie,
    // earlier diarization start wins (speaker_00).
    #[test]
    fn overlap_parziale_prevale() {
        let a = assign_speaker(&span(4.0, 6.0), &diar()).unwrap();
        assert_eq!(a.speaker.as_deref(), Some("speaker_00"));
        assert!((a.overlap_seconds - 1.0).abs() < 1e-9);
        assert!((a.overlap_ratio - 0.5).abs() < 1e-9);
    }

    // Python test_overlap_maggiore_vince: spk0 0.5s, spk1 3.0s.
    #[test]
    fn overlap_maggiore_vince() {
        let a = assign_speaker(&span(4.5, 8.0), &diar()).unwrap();
        assert_eq!(a.speaker.as_deref(), Some("speaker_01"));
        assert!((a.overlap_ratio - 3.0 / 3.5).abs() < 1e-3);
    }

    // Python test_nessun_overlap_speaker_none.
    #[test]
    fn nessun_overlap_speaker_none() {
        let a = assign_speaker(&span(10.5, 11.5), &diar()).unwrap();
        assert_eq!(a.speaker, None);
        assert_eq!(a.overlap_seconds, 0.0);
    }

    // Python test_transcript_a_cavallo_due_speaker (segment inside speaker 0).
    #[test]
    fn transcript_a_cavallo_due_speaker() {
        let a = assign_speaker(&span(13.0, 14.0), &diar()).unwrap();
        assert_eq!(a.speaker.as_deref(), Some("speaker_00"));
        assert!((a.overlap_ratio - 1.0).abs() < 1e-9);
    }

    // Python test_segmento_invalido_sollevato.
    #[test]
    fn segmento_invalido_errore() {
        assert!(assign_speaker(&span(5.0, 5.0), &diar()).is_err());
    }

    // Python test_diarizzazione_vuota.
    #[test]
    fn diarizzazione_vuota() {
        let a = assign_speaker(&span(0.0, 1.0), &[]).unwrap();
        assert_eq!(a.speaker, None);
    }
}
