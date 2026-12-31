"use client";

import { useState, useCallback, useEffect } from 'react';
import { Button } from '@/components/ui/button';
import { ButtonGroup } from '@/components/ui/button-group';
import { Copy, FolderOpen, RefreshCw, Users } from 'lucide-react';
import { invoke } from '@tauri-apps/api/core';
import Analytics from '@/lib/analytics';
import { RetranscribeDialog } from './RetranscribeDialog';
import { useConfig } from '@/contexts/ConfigContext';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { toast } from 'sonner';


interface TranscriptButtonGroupProps {
  transcriptCount: number;
  onCopyTranscript: () => void;
  onOpenMeetingFolder: () => Promise<void>;
  meetingId?: string;
  meetingFolderPath?: string | null;
  onRefetchTranscripts?: () => Promise<void>;
}


export function TranscriptButtonGroup({
  transcriptCount,
  onCopyTranscript,
  onOpenMeetingFolder,
  meetingId,
  meetingFolderPath,
  onRefetchTranscripts,
}: TranscriptButtonGroupProps) {
  const { betaFeatures } = useConfig();
  const [showRetranscribeDialog, setShowRetranscribeDialog] = useState(false);
  const [isDiarizing, setIsDiarizing] = useState(false);
  const [diarizeError, setDiarizeError] = useState<string | null>(null);
  // Diarization provider preference ('auto' | 'cpu' | 'gpu'), persisted like other
  // settings in this app (localStorage, e.g. showConfidenceIndicator in ConfigContext).
  const [providerPreference, setProviderPreference] = useState<string>(() =>
    typeof window !== 'undefined' ? (localStorage.getItem('diarizationProvider') || 'auto') : 'auto'
  );
  // Effective provider + outcome of the last run (persisted across sessions).
  // Round 11: always visible in the bar (no container-width hiding) with the
  // detected count and elapsed time, not only in the backend log.
  interface LastDiarizeResult {
    providerUsed: string;
    gpuEffective: boolean;
    speakersDetected?: number | null;
    segmentsUpdated?: number | null;
    elapsedMs?: number | null;
    clusteringUsed?: string | null;
  }
  const [lastResult, setLastResult] = useState<LastDiarizeResult | null>(() => {
    try {
      if (typeof window === 'undefined') return null;
      const raw = localStorage.getItem('diarizationLastResult') || localStorage.getItem('diarizationLastProvider');
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  });

  // Speaker-recognition options dialog (round 11): the Speakers button opens
  // these instead of running immediately, so the user can force the known
  // speaker count (the reliable mitigation on long recordings where auto
  // detection over-counts) or pick a clustering threshold preset.
  const [showSpeakersDialog, setShowSpeakersDialog] = useState(false);
  const [numSpeakersInput, setNumSpeakersInput] = useState<string>(() =>
    typeof window !== 'undefined' ? (localStorage.getItem('diarizationNumSpeakers') || '') : ''
  );
  const [thresholdPreset, setThresholdPreset] = useState<string>(() =>
    typeof window !== 'undefined' ? (localStorage.getItem('diarizationClusterThreshold') || 'default') : 'default'
  );
  // Clustering engine (round 16): MS-SphereVBx is the default since round 25
  // (better count/DER on long benchmarks, HAC automatic fallback);
  // 'hac' remains selectable as fallback; persisted.
  const [clusteringPreference, setClusteringPreference] = useState<string>(() =>
    typeof window !== 'undefined' ? (localStorage.getItem('diarizationClusteringEngine') || 'spherevbx') : 'spherevbx'
  );

  const handleProviderPreferenceChange = useCallback((value: string) => {
    setProviderPreference(value);
    try { localStorage.setItem('diarizationProvider', value); } catch { /* private mode */ }
  }, []);

  const handleNumSpeakersChange = useCallback((value: string) => {
    setNumSpeakersInput(value);
    try { localStorage.setItem('diarizationNumSpeakers', value); } catch { /* private mode */ }
  }, []);

  const handleThresholdPresetChange = useCallback((value: string) => {
    setThresholdPreset(value);
    try { localStorage.setItem('diarizationClusterThreshold', value); } catch { /* private mode */ }
  }, []);

  const handleClusteringPreferenceChange = useCallback((value: string) => {
    setClusteringPreference(value);
    try { localStorage.setItem('diarizationClusteringEngine', value); } catch { /* private mode */ }
  }, []);

  // Round 17: per-meeting speaker rename map (backend overlay; segments keep
  // their raw speaker_XX keys).
  interface SpeakerLabelRow {
    key: string;
    displayName: string | null;
    segmentCount: number;
  }
  const [speakerLabels, setSpeakerLabels] = useState<SpeakerLabelRow[]>([]);
  const [draftNames, setDraftNames] = useState<Record<string, string>>({});
  const [labelsLoading, setLabelsLoading] = useState(false);
  const [labelsError, setLabelsError] = useState<string | null>(null);
  const [savingLabels, setSavingLabels] = useState(false);

  const speakerKeyLabel = useCallback((key: string, displayName?: string | null): string => {
    if (displayName) return displayName;
    const m = /^speaker_(\d+)$/.exec(key);
    return m ? `Speaker ${parseInt(m[1], 10) + 1}` : key;
  }, []);

  const parseBackendError = useCallback((err: unknown, fallback: string): string => {
    if (typeof err === 'string') {
      try {
        const parsed = JSON.parse(err);
        if (parsed && typeof parsed.message === 'string') return parsed.message;
      } catch { /* not JSON */ }
      return err;
    }
    return fallback;
  }, []);

  const loadSpeakerLabels = useCallback(async () => {
    if (!meetingId) return;
    setLabelsLoading(true);
    setLabelsError(null);
    try {
      const rows = await invoke<SpeakerLabelRow[]>('get_speaker_labels', { meetingId });
      setSpeakerLabels(rows);
      const drafts: Record<string, string> = {};
      for (const r of rows) drafts[r.key] = r.displayName ?? '';
      setDraftNames(drafts);
    } catch (err) {
      setLabelsError(parseBackendError(err, 'Could not load speaker labels.'));
    } finally {
      setLabelsLoading(false);
    }
  }, [meetingId, parseBackendError]);

  useEffect(() => {
    if (showSpeakersDialog) {
      void loadSpeakerLabels();
    }
  }, [showSpeakersDialog, loadSpeakerLabels]);

  const handleSaveSpeakerNames = useCallback(async () => {
    if (!meetingId || savingLabels) return;
    const collapse = (s: string) => s.split(/\s+/).filter(Boolean).join(' ');
    const changed = speakerLabels.filter(
      (r) => collapse(draftNames[r.key] ?? '') !== (r.displayName ?? '')
    );
    if (changed.length === 0) {
      toast.info('No speaker name changes to save.');
      return;
    }
    setSavingLabels(true);
    setLabelsError(null);
    try {
      for (const r of changed) {
        await invoke('rename_speaker', {
          meetingId,
          speakerKey: r.key,
          displayName: draftNames[r.key] ?? '',
        });
      }
      await loadSpeakerLabels();
      if (onRefetchTranscripts) await onRefetchTranscripts();
      toast.success('Speaker names saved.');
    } catch (err) {
      setLabelsError(parseBackendError(err, 'Could not save speaker names.'));
    } finally {
      setSavingLabels(false);
    }
  }, [meetingId, savingLabels, speakerLabels, draftNames, loadSpeakerLabels, onRefetchTranscripts, parseBackendError]);

  const parsedNumSpeakers = numSpeakersInput.trim() === '' ? null : Number.parseInt(numSpeakersInput, 10);
  const numSpeakersValid =
    parsedNumSpeakers === null ||
    (Number.isInteger(parsedNumSpeakers) && parsedNumSpeakers >= 1 && parsedNumSpeakers <= 20);

  const providerBadgeLabel = lastResult
    ? lastResult.gpuEffective
      ? (lastResult.providerUsed === 'directml-gpu' ? 'DirectML GPU' : `${lastResult.providerUsed} GPU`)
      : 'CPU'
    : null;

  const formatElapsed = (ms?: number | null): string | null => {
    if (ms == null || !Number.isFinite(ms)) return null;
    const s = ms / 1000;
    if (s >= 60) return `${Math.floor(s / 60)}m ${String(Math.round(s % 60)).padStart(2, '0')}s`;
    return `${s.toFixed(1)}s`;
  };

  const clusteringBadgeLabel = lastResult?.clusteringUsed === 'spherevbx-ms'
    ? 'SphereVBx'
    : lastResult?.clusteringUsed === 'hac-fallback'
      ? 'SphereVBx→HAC'
      : null;

  const lastResultText = lastResult
    ? [
        lastResult.speakersDetected != null ? `${lastResult.speakersDetected} speakers` : null,
        formatElapsed(lastResult.elapsedMs),
        providerBadgeLabel,
        clusteringBadgeLabel,
      ].filter(Boolean).join(' · ')
    : null;

  const lastResultTitle = lastResult
    ? [
        `Last speaker-recognition run: provider ${lastResult.providerUsed}${lastResult.gpuEffective ? ' (GPU effective)' : ''}`,
        lastResult.speakersDetected != null ? `speakers detected: ${lastResult.speakersDetected}` : null,
        lastResult.segmentsUpdated != null ? `segments labelled: ${lastResult.segmentsUpdated}` : null,
        formatElapsed(lastResult.elapsedMs) ? `elapsed: ${formatElapsed(lastResult.elapsedMs)}` : null,
        lastResult.clusteringUsed ? `clustering: ${lastResult.clusteringUsed}` : null,
      ].filter(Boolean).join(' · ')
    : undefined;

  // Offline speaker recognition (diarize_meeting): post-stop only, additive command.
  // Optional numSpeakers (forced count) / clusterThreshold (preset) come from
  // the options dialog; omitted = backend defaults (auto count, default threshold).
  const handleRecognizeSpeakers = useCallback(async () => {
    if (!meetingId || isDiarizing || !numSpeakersValid) return;
    setIsDiarizing(true);
    setDiarizeError(null);
    setShowSpeakersDialog(false);
    try {
      const result = await invoke<{
        providerUsed?: string;
        gpuEffective?: boolean;
        speakersDetected?: number;
        segmentsUpdated?: number;
        elapsedMs?: number;
        clusteringUsed?: string;
      }>('diarize_meeting', {
        meetingId,
        providerPreference,
        ...(parsedNumSpeakers != null ? { numSpeakers: parsedNumSpeakers } : {}),
        ...(thresholdPreset !== 'default' ? { clusterThreshold: Number.parseFloat(thresholdPreset) } : {}),
        ...(clusteringPreference === 'spherevbx' ? { clusteringEngine: 'spherevbx' } : {}),
      });
      if (result && typeof result.providerUsed === 'string') {
        const info: LastDiarizeResult = {
          providerUsed: result.providerUsed,
          gpuEffective: !!result.gpuEffective,
          speakersDetected: result.speakersDetected ?? null,
          segmentsUpdated: result.segmentsUpdated ?? null,
          elapsedMs: result.elapsedMs ?? null,
          clusteringUsed: result.clusteringUsed ?? null,
        };
        setLastResult(info);
        try {
          localStorage.setItem('diarizationLastResult', JSON.stringify(info));
          localStorage.setItem('diarizationLastProvider', JSON.stringify({ providerUsed: info.providerUsed, gpuEffective: info.gpuEffective }));
        } catch { /* ignore */ }
        const providerLabel = info.gpuEffective
          ? (info.providerUsed === 'directml-gpu' ? 'DirectML GPU' : `${info.providerUsed} GPU`)
          : 'CPU';
        toast.success(
          `Speaker recognition complete: ${info.speakersDetected ?? '?'} speakers (${providerLabel}${formatElapsed(info.elapsedMs) ? `, ${formatElapsed(info.elapsedMs)}` : ''})`
        );
      }
      if (onRefetchTranscripts) {
        await onRefetchTranscripts();
      }
    } catch (err) {
      // Backend returns structured JSON errors: {"code": "...", "message": "..."}
      let message = 'Speaker recognition failed.';
      if (typeof err === 'string') {
        try {
          const parsed = JSON.parse(err);
          if (parsed && typeof parsed.message === 'string') message = parsed.message;
          else message = err;
        } catch {
          message = err;
        }
      }
      setDiarizeError(message);
    } finally {
      setIsDiarizing(false);
    }
  }, [meetingId, isDiarizing, onRefetchTranscripts, providerPreference, parsedNumSpeakers, thresholdPreset, numSpeakersValid, clusteringPreference]);

  const handleRetranscribeComplete = useCallback(async () => {
    // Refetch transcripts to show the updated data
    if (onRefetchTranscripts) {
      await onRefetchTranscripts();
    }
  }, [onRefetchTranscripts]);

  return (
    <div className="flex flex-wrap items-center justify-center w-full gap-2 min-w-0">
      <ButtonGroup>
        <Button
          variant="outline"
          size="sm"
          className="px-2 @[22rem]:px-3"
          onClick={() => {
            Analytics.trackButtonClick('copy_transcript', 'meeting_details');
            onCopyTranscript();
          }}
          disabled={transcriptCount === 0}
          title={transcriptCount === 0 ? 'No transcript available' : 'Copy Transcript'}
        >
          <Copy />
          <span className="hidden @[22rem]:inline">Copy</span>
        </Button>

        <Button
          size="sm"
          variant="outline"
          className="px-2 @[22rem]:px-4"
          onClick={() => {
            Analytics.trackButtonClick('open_recording_folder', 'meeting_details');
            onOpenMeetingFolder();
          }}
          title="Open Recording Folder"
        >
          <FolderOpen className="@[22rem]:mr-2" size={18} />
          <span className="hidden @[22rem]:inline">Recording</span>
        </Button>

        {meetingId && meetingFolderPath && (
          <Button
            size="sm"
            variant="outline"
            className="px-2 @[22rem]:px-4"
            onClick={() => {
              Analytics.trackButtonClick('recognize_speakers', 'meeting_details');
              setShowSpeakersDialog(true);
            }}
            disabled={transcriptCount === 0 || isDiarizing}
            title={transcriptCount === 0 ? 'No transcript available' : 'Recognize speakers'}
          >
            <Users className="@[22rem]:mr-2" size={18} />
            <span className="hidden @[22rem]:inline">{isDiarizing ? 'Recognizing…' : 'Speakers'}</span>
            {providerBadgeLabel && !isDiarizing && (
              <span className="text-[10px] font-medium text-gray-500 bg-gray-100 rounded px-1 py-0.5 ml-1 whitespace-nowrap" title={lastResultTitle}>
                {providerBadgeLabel}
              </span>
            )}
          </Button>
        )}

        {betaFeatures.importAndRetranscribe && meetingId && meetingFolderPath && (
          <Button
            size="sm"
            variant="outline"
            className="bg-gradient-to-r from-blue-50 to-purple-50 hover:from-blue-100 hover:to-purple-100 border-blue-200 px-2 @[22rem]:px-4"
            onClick={() => {
              Analytics.trackButtonClick('enhance_transcript', 'meeting_details');
              setShowRetranscribeDialog(true);
            }}
            title="Retranscribe to enhance your recorded audio"
          >
            <RefreshCw className="@[22rem]:mr-2" size={18} />
            <span className="hidden @[22rem]:inline">Enhance</span>
          </Button>
        )}
      </ButtonGroup>

      {lastResultText && !isDiarizing && (
        <span className="text-[11px] text-gray-500 whitespace-nowrap overflow-hidden text-ellipsis min-w-0 max-w-[14rem]" title={lastResultTitle}>
          {lastResultText}
        </span>
      )}

      {diarizeError && (
        <span className="text-xs text-red-500" role="alert">{diarizeError}</span>
      )}

      {meetingId && meetingFolderPath && (
        <Dialog open={showSpeakersDialog} onOpenChange={setShowSpeakersDialog}>
          <DialogContent className="w-[calc(100vw-2rem)] sm:max-w-[420px] max-w-[420px] max-h-[90vh] overflow-y-auto overflow-x-hidden">
            <DialogHeader>
              <DialogTitle className="flex items-center gap-2">
                <Users className="h-5 w-5" />
                Recognize speakers
              </DialogTitle>
              <DialogDescription>
                Offline speaker recognition for this recording. If you know how many
                people were in the call, set the expected count — on long recordings
                automatic detection can over-count speakers.
              </DialogDescription>
            </DialogHeader>

            <div className="space-y-4 min-w-0">
              <div className="space-y-1.5 min-w-0">
                <label htmlFor="diarize-provider" className="text-sm font-medium">Provider</label>
                <select
                  id="diarize-provider"
                  aria-label="Speaker recognition provider"
                  title="Auto tries GPU (DirectML) when available, then falls back to CPU"
                  value={providerPreference}
                  onChange={(e) => handleProviderPreferenceChange(e.target.value)}
                  disabled={isDiarizing}
                  className="w-full min-w-0 h-9 rounded-md border border-gray-300 bg-white px-2 text-sm text-gray-700 disabled:opacity-50"
                >
                  <option value="auto">Auto</option>
                  <option value="cpu">CPU</option>
                  <option value="gpu">GPU (DirectML)</option>
                </select>
                <p className="text-xs text-gray-500">GPU uses DirectML for the neural networks; feature extraction still runs on CPU.</p>
              </div>

              <div className="space-y-1.5 min-w-0">
                <label htmlFor="diarize-clustering" className="text-sm font-medium">Clustering</label>
                <select
                  id="diarize-clustering"
                  aria-label="Speaker clustering engine"
                  title="SphereVBx MS runs on the ORT engine (provider above still applies) with automatic HAC fallback"
                  value={clusteringPreference}
                  onChange={(e) => handleClusteringPreferenceChange(e.target.value)}
                  disabled={isDiarizing}
                  className="w-full min-w-0 h-9 rounded-md border border-gray-300 bg-white px-2 text-sm text-gray-700 disabled:opacity-50"
                >
                  <option value="hac">HAC (fallback)</option>
                  <option value="spherevbx">SphereVBx MS (default)</option>
                </select>
                <p className="text-xs text-gray-500">Default: SphereVBx MS. If it fails, HAC runs automatically and the result shows it.</p>
              </div>

              <div className="space-y-1.5 min-w-0">
                <label htmlFor="diarize-count" className="text-sm font-medium">Expected speakers</label>
                <input
                  id="diarize-count"
                  type="number"
                  min={1}
                  max={20}
                  step={1}
                  inputMode="numeric"
                  placeholder="Auto (detect automatically)"
                  value={numSpeakersInput}
                  onChange={(e) => handleNumSpeakersChange(e.target.value)}
                  disabled={isDiarizing}
                  className="w-full min-w-0 h-9 rounded-md border border-gray-300 bg-white px-2 text-sm text-gray-700 disabled:opacity-50"
                />
                {!numSpeakersValid && (
                  <p className="text-xs text-red-500" role="alert">Enter a whole number between 1 and 20, or leave empty for auto.</p>
                )}
              </div>

              <div className="space-y-1.5 min-w-0">
                <label htmlFor="diarize-threshold" className="text-sm font-medium">Clustering preset</label>
                <select
                  id="diarize-threshold"
                  aria-label="Speaker clustering threshold preset"
                  title="Only affects automatic detection (ignored when an expected speaker count is set)"
                  value={thresholdPreset}
                  onChange={(e) => handleThresholdPresetChange(e.target.value)}
                  disabled={isDiarizing}
                  className="w-full min-w-0 h-9 rounded-md border border-gray-300 bg-white px-2 text-sm text-gray-700 disabled:opacity-50"
                >
                  <option value="default">Default (recommended)</option>
                  <option value="0.65">0.65 · more speakers</option>
                  <option value="0.8">0.8 · balanced</option>
                  <option value="0.95">0.95 · fewer speakers</option>
                  <option value="1.1">1.1 · fewest speakers</option>
                </select>
                <p className="text-xs text-gray-500">Lower values detect more speakers; higher values merge more aggressively.</p>
              </div>

              <div className="space-y-1.5 min-w-0 border-t pt-3">
                <span className="text-sm font-medium">Rename speakers</span>
                {labelsLoading && (
                  <p className="text-xs text-gray-500">Loading speakers…</p>
                )}
                {labelsError && (
                  <p className="text-xs text-red-500" role="alert">{labelsError}</p>
                )}
                {!labelsLoading && !labelsError && speakerLabels.length === 0 && (
                  <p className="text-xs text-gray-500">No speakers identified yet: run Recognize speakers first.</p>
                )}
                {speakerLabels.map((row) => (
                  <div key={row.key} className="flex items-center gap-2 min-w-0">
                    <span className="text-xs text-gray-600 whitespace-nowrap" title={row.key}>
                      {speakerKeyLabel(row.key, row.displayName)}
                    </span>
                    <span className="text-[11px] text-gray-400 whitespace-nowrap">({row.segmentCount})</span>
                    <input
                      aria-label={`Name for ${speakerKeyLabel(row.key, row.displayName)}`}
                      type="text"
                      placeholder={speakerKeyLabel(row.key, null)}
                      value={draftNames[row.key] ?? ''}
                      onChange={(e) => setDraftNames((prev) => ({ ...prev, [row.key]: e.target.value }))}
                      disabled={savingLabels || isDiarizing}
                      className="flex-1 min-w-0 h-8 rounded-md border border-gray-300 bg-white px-2 text-sm text-gray-700 disabled:opacity-50"
                    />
                  </div>
                ))}
                {speakerLabels.length > 0 && (
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={handleSaveSpeakerNames}
                    disabled={savingLabels || labelsLoading || isDiarizing}
                  >
                    {savingLabels ? 'Saving…' : 'Save names'}
                  </Button>
                )}
                <p className="text-xs text-gray-500">Leave empty to reset to &quot;Speaker N&quot;. Names apply to this meeting only.</p>
              </div>
            </div>

            <DialogFooter>
              <Button variant="outline" onClick={() => setShowSpeakersDialog(false)} disabled={isDiarizing}>
                Cancel
              </Button>
              <Button
                onClick={handleRecognizeSpeakers}
                disabled={transcriptCount === 0 || isDiarizing || !numSpeakersValid}
                title={transcriptCount === 0 ? 'No transcript available' : undefined}
              >
                {isDiarizing ? 'Recognizing…' : 'Run recognition'}
              </Button>
            </DialogFooter>
          </DialogContent>
        </Dialog>
      )}

      {betaFeatures.importAndRetranscribe && meetingId && meetingFolderPath && (
        <RetranscribeDialog
          open={showRetranscribeDialog}
          onOpenChange={setShowRetranscribeDialog}
          meetingId={meetingId}
          meetingFolderPath={meetingFolderPath}
          onComplete={handleRetranscribeComplete}
        />
      )}
    </div>
  );
}
