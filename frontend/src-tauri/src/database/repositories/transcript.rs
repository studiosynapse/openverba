use crate::api::{TranscriptSearchResult, TranscriptSegment};
use crate::database::models::Transcript;
use chrono::Utc;
use serde::Serialize;
use sqlx::{Connection, Error as SqlxError, SqlitePool};
use log::{error, info};
use std::collections::HashMap;
use uuid::Uuid;

/// One distinct diarization speaker key of a meeting with its optional
/// user-assigned display name (round 17 rename map).
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SpeakerLabel {
    pub key: String,
    pub display_name: Option<String>,
    pub segment_count: i64,
}

/// Sort key for speaker keys: `speaker_NN` numerically first, others after
/// in lexical order. Returns the numeric part for speaker_NN keys.
fn speaker_key_order(key: &str) -> (u8, i64, String) {
    if let Some(rest) = key.strip_prefix("speaker_") {
        if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
            if let Ok(n) = rest.parse::<i64>() {
                return (0, n, String::new());
            }
        }
    }
    (1, 0, key.to_string())
}

pub struct TranscriptsRepository;

impl TranscriptsRepository {
    /// Saves a new meeting and its associated transcript segments.
    /// This function uses a transaction to ensure that either both the meeting
    /// and all its transcripts are saved, or none of them are.
    pub async fn save_transcript(
        pool: &SqlitePool,
        meeting_title: &str,
        transcripts: &[TranscriptSegment],
        folder_path: Option<String>,
    ) -> Result<String, SqlxError> {
        let meeting_id = format!("meeting-{}", Uuid::new_v4());

        let mut conn = pool.acquire().await?;
        let mut transaction = conn.begin().await?;

        let now = Utc::now();

        // 1. Create the new meeting
        let result = sqlx::query(
            "INSERT INTO meetings (id, title, created_at, updated_at, folder_path) VALUES (?, ?, ?, ?, ?)",
        )
        .bind(&meeting_id)
        .bind(meeting_title)
        .bind(now)
        .bind(now)
        .bind(&folder_path)
        .execute(&mut *transaction)
        .await;

        if let Err(e) = result {
            error!("Failed to create meeting with id: {}", meeting_id);
            transaction.rollback().await?;
            return Err(e);
        }

        info!("Successfully created meeting with id: {}", meeting_id);

        // 2. Save each transcript segment with audio timing fields
        for segment in transcripts {
            let transcript_id = format!("transcript-{}", Uuid::new_v4());
            let result = sqlx::query(
                "INSERT INTO transcripts (id, meeting_id, transcript, timestamp, audio_start_time, audio_end_time, duration)
                 VALUES (?, ?, ?, ?, ?, ?, ?)"
            )
            .bind(&transcript_id)
            .bind(&meeting_id)
            .bind(&segment.text)
            .bind(&segment.timestamp)
            .bind(segment.audio_start_time)
            .bind(segment.audio_end_time)
            .bind(segment.duration)
            .execute(&mut *transaction)
            .await;

            if let Err(e) = result {
                error!("Failed to save transcript segment for meeting {}", meeting_id);
                transaction.rollback().await?;
                return Err(e);
            }
        }

        info!(
            "Successfully saved {} transcript segments for meeting {}",
            transcripts.len(),
            meeting_id
        );

        // Commit the transaction
        transaction.commit().await?;

        Ok(meeting_id)
    }

    /// Sets the diarization speaker label for a single transcript segment.
    /// Dedicated per-segment update used by offline diarization post-processing;
    /// does not alter the INSERT path in `save_transcript`.
    pub async fn update_speaker(
        pool: &SqlitePool,
        transcript_id: &str,
        speaker: Option<&str>,
    ) -> Result<bool, SqlxError> {
        let result = sqlx::query("UPDATE transcripts SET speaker = ? WHERE id = ?")
            .bind(speaker)
            .bind(transcript_id)
            .execute(pool)
            .await?;
        Ok(result.rows_affected() > 0)
    }

    /// Display-name map for one meeting (round 17). Segments are never
    /// rewritten; this map is the single source for label resolution.
    pub async fn speaker_name_map(
        pool: &SqlitePool,
        meeting_id: &str,
    ) -> Result<HashMap<String, String>, SqlxError> {
        let rows: Vec<(String, String)> = sqlx::query_as(
            "SELECT speaker_key, display_name FROM meeting_speaker_names WHERE meeting_id = ?",
        )
        .bind(meeting_id)
        .fetch_all(pool)
        .await?;
        Ok(rows.into_iter().collect())
    }

    /// Centralized display overlay (round 17): replaces each transcript's
    /// raw `speaker_XX` key with the mapped display name when one exists.
    /// Applied by `MeetingsRepository::get_meeting_transcripts_paginated`,
    /// the single read path feeding UI, summary generation and copy/export.
    pub fn apply_speaker_names(transcripts: &mut [Transcript], map: &HashMap<String, String>) {
        if map.is_empty() {
            return;
        }
        for t in transcripts.iter_mut() {
            if let Some(key) = &t.speaker {
                if let Some(name) = map.get(key) {
                    t.speaker = Some(name.clone());
                }
            }
        }
    }

    /// Distinct speaker keys present in a meeting's segments, ordered by
    /// speaker number, with counts and mapped names (round 17).
    pub async fn get_speaker_labels(
        pool: &SqlitePool,
        meeting_id: &str,
    ) -> Result<Vec<SpeakerLabel>, SqlxError> {
        let rows: Vec<(String, i64)> = sqlx::query_as(
            "SELECT speaker, COUNT(*) FROM transcripts
             WHERE meeting_id = ? AND speaker IS NOT NULL AND TRIM(speaker) <> ''
             GROUP BY speaker",
        )
        .bind(meeting_id)
        .fetch_all(pool)
        .await?;
        let map = Self::speaker_name_map(pool, meeting_id).await?;
        let mut labels: Vec<SpeakerLabel> = rows
            .into_iter()
            .map(|(key, count)| SpeakerLabel {
                display_name: map.get(&key).cloned(),
                key,
                segment_count: count,
            })
            .collect();
        labels.sort_by_key(|l| speaker_key_order(&l.key));
        Ok(labels)
    }

    /// Whether `speaker_key` occurs in at least one segment of the meeting.
    pub async fn speaker_key_exists(
        pool: &SqlitePool,
        meeting_id: &str,
        speaker_key: &str,
    ) -> Result<bool, SqlxError> {
        let found: Option<(i64,)> = sqlx::query_as(
            "SELECT 1 FROM transcripts WHERE meeting_id = ? AND speaker = ? LIMIT 1",
        )
        .bind(meeting_id)
        .bind(speaker_key)
        .fetch_optional(pool)
        .await?;
        Ok(found.is_some())
    }

    /// Upsert a display name for (meeting, speaker_key).
    pub async fn set_speaker_name(
        pool: &SqlitePool,
        meeting_id: &str,
        speaker_key: &str,
        display_name: &str,
    ) -> Result<(), SqlxError> {
        sqlx::query(
            "INSERT INTO meeting_speaker_names (meeting_id, speaker_key, display_name)
             VALUES (?, ?, ?)
             ON CONFLICT(meeting_id, speaker_key)
             DO UPDATE SET display_name = excluded.display_name",
        )
        .bind(meeting_id)
        .bind(speaker_key)
        .bind(display_name)
        .execute(pool)
        .await?;
        Ok(())
    }

    /// Remove a display name (label falls back to "Speaker N").
    pub async fn delete_speaker_name(
        pool: &SqlitePool,
        meeting_id: &str,
        speaker_key: &str,
    ) -> Result<(), SqlxError> {
        sqlx::query(
            "DELETE FROM meeting_speaker_names WHERE meeting_id = ? AND speaker_key = ?",
        )
        .bind(meeting_id)
        .bind(speaker_key)
        .execute(pool)
        .await?;
        Ok(())
    }

    /// Searches for a query string within the transcripts.
    /// It returns a list of matching transcripts with context.
    pub async fn search_transcripts(
        pool: &SqlitePool,
        query: &str,
    ) -> Result<Vec<TranscriptSearchResult>, SqlxError> {
        if query.trim().is_empty() {
            return Ok(Vec::new());
        }

        let search_query = format!("%{}%", query.to_lowercase());

        let rows = sqlx::query_as::<_, (String, String, String, String)>(
            "SELECT m.id, m.title, t.transcript, t.timestamp
             FROM meetings m
             JOIN transcripts t ON m.id = t.meeting_id
             WHERE LOWER(t.transcript) LIKE ?",
        )
        .bind(&search_query)
        .fetch_all(pool)
        .await?;

        let results = rows
            .into_iter()
            .map(|(id, title, transcript, timestamp)| {
                let match_context = Self::get_match_context(&transcript, query);
                TranscriptSearchResult {
                    id,
                    title,
                    match_context,
                    timestamp,
                }
            })
            .collect();

        Ok(results)
    }

    /// Helper function to extract a snippet of text around the first match of a query.
    fn get_match_context(transcript: &str, query: &str) -> String {
        let transcript_lower = transcript.to_lowercase();
        let query_lower = query.to_lowercase();

        match transcript_lower.find(&query_lower) {
            Some(match_index) => {
                let start_index = match_index.saturating_sub(100);
                let end_index = (match_index + query.len() + 100).min(transcript.len());

                let mut context = String::new();
                if start_index > 0 {
                    context.push_str("...");
                }
                context.push_str(&transcript[start_index..end_index]);
                if end_index < transcript.len() {
                    context.push_str("...");
                }
                context
            }
            None => transcript.chars().take(200).collect(), // Fallback to the start of the transcript
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn test_pool() -> SqlitePool {
        let pool = SqlitePool::connect("sqlite::memory:").await.unwrap();
        sqlx::query(
            "CREATE TABLE transcripts (
                id TEXT PRIMARY KEY, meeting_id TEXT NOT NULL, transcript TEXT NOT NULL,
                timestamp TEXT NOT NULL, summary TEXT, action_items TEXT, key_points TEXT,
                audio_start_time REAL, audio_end_time REAL, duration REAL, speaker TEXT
             )",
        )
        .execute(&pool)
        .await
        .unwrap();
        sqlx::query(
            "CREATE TABLE meeting_speaker_names (
                meeting_id TEXT NOT NULL, speaker_key TEXT NOT NULL, display_name TEXT NOT NULL,
                PRIMARY KEY (meeting_id, speaker_key)
             )",
        )
        .execute(&pool)
        .await
        .unwrap();
        pool
    }

    async fn seed(pool: &SqlitePool, id: &str, meeting: &str, speaker: Option<&str>) {
        sqlx::query(
            "INSERT INTO transcripts (id, meeting_id, transcript, timestamp, speaker)
             VALUES (?, ?, 'x', '00:00', ?)",
        )
        .bind(id)
        .bind(meeting)
        .bind(speaker)
        .execute(pool)
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn speaker_labels_overlay_and_rename_roundtrip() {
        let pool = test_pool().await;
        seed(&pool, "t1", "m1", Some("speaker_00")).await;
        seed(&pool, "t2", "m1", Some("speaker_00")).await;
        seed(&pool, "t3", "m1", Some("speaker_01")).await;
        seed(&pool, "t4", "m1", None).await;
        seed(&pool, "t5", "m2", Some("speaker_00")).await;

        let labels = TranscriptsRepository::get_speaker_labels(&pool, "m1").await.unwrap();
        assert_eq!(labels.len(), 2);
        assert_eq!(labels[0].key, "speaker_00");
        assert_eq!(labels[0].segment_count, 2);
        assert_eq!(labels[0].display_name, None);
        assert_eq!(labels[1].key, "speaker_01");

        TranscriptsRepository::set_speaker_name(&pool, "m1", "speaker_00", "Alice")
            .await
            .unwrap();
        // upsert over same key
        TranscriptsRepository::set_speaker_name(&pool, "m1", "speaker_00", "Alice B.")
            .await
            .unwrap();
        let map = TranscriptsRepository::speaker_name_map(&pool, "m1").await.unwrap();
        assert_eq!(map.get("speaker_00").map(|s| s.as_str()), Some("Alice B."));
        assert!(!map.contains_key("speaker_01"));

        // per-meeting isolation: m2 has no names
        let map2 = TranscriptsRepository::speaker_name_map(&pool, "m2").await.unwrap();
        assert!(map2.is_empty());

        // overlay on model structs
        let mut rows: Vec<Transcript> = vec![
            Transcript {
                id: "t1".into(), meeting_id: "m1".into(), transcript: "x".into(),
                timestamp: "00:00".into(), summary: None, action_items: None,
                key_points: None, audio_start_time: None, audio_end_time: None,
                duration: None, speaker: Some("speaker_00".into()),
            },
            Transcript {
                id: "t3".into(), meeting_id: "m1".into(), transcript: "x".into(),
                timestamp: "00:00".into(), summary: None, action_items: None,
                key_points: None, audio_start_time: None, audio_end_time: None,
                duration: None, speaker: Some("speaker_01".into()),
            },
        ];
        TranscriptsRepository::apply_speaker_names(&mut rows, &map);
        assert_eq!(rows[0].speaker.as_deref(), Some("Alice B."));
        assert_eq!(rows[1].speaker.as_deref(), Some("speaker_01"));

        assert!(TranscriptsRepository::speaker_key_exists(&pool, "m1", "speaker_01").await.unwrap());
        assert!(!TranscriptsRepository::speaker_key_exists(&pool, "m1", "speaker_07").await.unwrap());

        TranscriptsRepository::delete_speaker_name(&pool, "m1", "speaker_00").await.unwrap();
        let labels = TranscriptsRepository::get_speaker_labels(&pool, "m1").await.unwrap();
        assert_eq!(labels[0].display_name, None);
    }
}
