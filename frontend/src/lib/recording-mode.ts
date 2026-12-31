/**
 * Recording transcription mode.
 *
 * - 'live'     Live transcription: transcribe while recording with the live
 *              engine (Parakeet/Whisper). Default; behavior unchanged.
 * - 'deferred' Record & transcribe later: audio only, no live transcription
 *              worker and no ASR model required. The meeting is saved with its
 *              audio and can be transcribed later from the meeting page with
 *              the batch pipeline.
 */
export type RecordingMode = 'live' | 'deferred';

export const RECORDING_MODE_LABELS: Record<RecordingMode, string> = {
  live: 'Live transcription',
  deferred: 'Record & transcribe later',
};

export const RECORDING_MODE_HELPERS: Record<RecordingMode, string> = {
  live: 'Transcribe while you meet (Parakeet v3)',
  deferred: 'Save the audio now, transcribe after the call with any model (Cohere, TinyASR, Parakeet, Whisper)',
};

export const RECORDING_MODE_PREFERENCE_KEY = 'recordingTranscriptionMode';
export const ACTIVE_RECORDING_MODE_KEY = 'activeRecordingMode';

function normalizeMode(value: string | null): RecordingMode | null {
  return value === 'live' || value === 'deferred' ? value : null;
}

/** Mode chosen by the user for the next recording (localStorage, default 'live'). */
export function getRecordingModePreference(): RecordingMode {
  if (typeof window === 'undefined') return 'live';
  try {
    return normalizeMode(window.localStorage.getItem(RECORDING_MODE_PREFERENCE_KEY)) ?? 'live';
  } catch {
    return 'live';
  }
}

export function setRecordingModePreference(mode: RecordingMode): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(RECORDING_MODE_PREFERENCE_KEY, mode);
  } catch {
    // Preference writes are non-critical.
  }
}

/** Mode of the recording currently in progress (sessionStorage), if any. */
export function getActiveRecordingMode(): RecordingMode | null {
  if (typeof window === 'undefined') return null;
  try {
    return normalizeMode(window.sessionStorage.getItem(ACTIVE_RECORDING_MODE_KEY));
  } catch {
    return null;
  }
}

export function setActiveRecordingMode(mode: RecordingMode): void {
  if (typeof window === 'undefined') return;
  try {
    window.sessionStorage.setItem(ACTIVE_RECORDING_MODE_KEY, mode);
  } catch {
    // Non-critical.
  }
}

export function clearActiveRecordingMode(): void {
  if (typeof window === 'undefined') return;
  try {
    window.sessionStorage.removeItem(ACTIVE_RECORDING_MODE_KEY);
  } catch {
    // Non-critical.
  }
}
