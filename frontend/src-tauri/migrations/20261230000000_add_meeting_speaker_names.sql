-- Migration: per-meeting display names for diarization speaker keys (round 17).
-- Segments keep storing the stable speaker_XX key in transcripts.speaker;
-- this map only changes how the label is resolved for display/summary/export.
-- The same speaker key may carry a different name in different meetings.

CREATE TABLE IF NOT EXISTS meeting_speaker_names (
    meeting_id TEXT NOT NULL,
    speaker_key TEXT NOT NULL,
    display_name TEXT NOT NULL,
    PRIMARY KEY (meeting_id, speaker_key)
);
