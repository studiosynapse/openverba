"use client";

import { Transcript, TranscriptSegmentData } from '@/types';
import { TranscriptView } from '@/components/TranscriptView';
import { VirtualizedTranscriptView } from '@/components/VirtualizedTranscriptView';
import { TranscriptButtonGroup } from './TranscriptButtonGroup';
import { RetranscribeDialog } from './RetranscribeDialog';
import { Button } from '@/components/ui/button';
import { Mic } from 'lucide-react';
import Analytics from '@/lib/analytics';
import { useMemo, useState } from 'react';

interface TranscriptPanelProps {
  transcripts: Transcript[];
  customPrompt: string;
  onPromptChange: (value: string) => void;
  onCopyTranscript: () => void;
  onOpenMeetingFolder: () => Promise<void>;
  isRecording: boolean;
  disableAutoScroll?: boolean;

  // Optional pagination props (when using virtualization)
  usePagination?: boolean;
  segments?: TranscriptSegmentData[];
  hasMore?: boolean;
  isLoadingMore?: boolean;
  totalCount?: number;
  loadedCount?: number;
  onLoadMore?: () => void;

  // Retranscription props
  meetingId?: string;
  meetingFolderPath?: string | null;
  onRefetchTranscripts?: () => Promise<void>;
}

export function TranscriptPanel({
  transcripts,
  customPrompt,
  onPromptChange,
  onCopyTranscript,
  onOpenMeetingFolder,
  isRecording,
  disableAutoScroll = false,
  usePagination = false,
  segments,
  hasMore,
  isLoadingMore,
  totalCount,
  loadedCount,
  onLoadMore,
  meetingId,
  meetingFolderPath,
  onRefetchTranscripts,
}: TranscriptPanelProps) {
  const [showTranscribeNowDialog, setShowTranscribeNowDialog] = useState(false);

  // Convert transcripts to segments if pagination is not used but we want virtualization
  const convertedSegments = useMemo(() => {
    if (usePagination && segments) {
      return segments;
    }
    // Convert transcripts to segments for virtualization
    return transcripts.map(t => ({
      id: t.id,
      timestamp: t.audio_start_time ?? 0,
      endTime: t.audio_end_time,
      text: t.text,
      confidence: t.confidence,
      speaker: t.speaker,
    }));
  }, [transcripts, usePagination, segments]);

  const transcriptCount = usePagination ? (totalCount ?? convertedSegments.length) : (transcripts?.length || 0);

  // Meeting recorded (or imported) with audio saved but no transcript yet:
  // offer the batch transcription pipeline right here. Not gated on the
  // import/retranscribe beta flag: deferred recordings rely on this CTA.
  const showTranscribeNowCta = transcriptCount === 0 && !!meetingId && !!meetingFolderPath && !isRecording;

  return (
    <div className="flex h-full min-w-0 w-full bg-white flex-col relative @container">
      {/* Title area */}
      <div className="p-4 border-b border-gray-200">
        <TranscriptButtonGroup
          transcriptCount={transcriptCount}
          onCopyTranscript={onCopyTranscript}
          onOpenMeetingFolder={onOpenMeetingFolder}
          meetingId={meetingId}
          meetingFolderPath={meetingFolderPath}
          onRefetchTranscripts={onRefetchTranscripts}
        />
      </div>

      {/* Transcript content - use virtualized view for better performance */}
      <div className="flex-1 overflow-hidden pb-4">
        {showTranscribeNowCta ? (
          <div className="h-full overflow-y-auto flex items-start justify-center px-4 pt-6">
            <div className="w-full max-w-xl rounded-lg border border-blue-200 bg-blue-50 p-5">
              <div className="flex items-start gap-3">
                <Mic className="h-5 w-5 text-blue-600 flex-shrink-0 mt-0.5" />
                <div className="min-w-0">
                  <h3 className="text-base font-semibold text-gray-900">Recorded without live transcription</h3>
                  <p className="text-sm text-gray-700 mt-1">
                    This meeting has audio saved but no transcript yet. Transcribe it now with Cohere Transcribe 2 Nano, TinyASR, Parakeet or Whisper.
                  </p>
                  <Button
                    size="sm"
                    className="mt-4 bg-blue-600 hover:bg-blue-700 text-white"
                    onClick={() => {
                      Analytics.trackButtonClick('transcribe_now', 'meeting_details');
                      setShowTranscribeNowDialog(true);
                    }}
                  >
                    <Mic className="h-4 w-4 mr-2" />
                    Transcribe now
                  </Button>
                </div>
              </div>
            </div>
          </div>
        ) : (
          <VirtualizedTranscriptView
            segments={convertedSegments}
            isRecording={isRecording}
            isPaused={false}
            isProcessing={false}
            isStopping={false}
            enableStreaming={false}
            showConfidence={true}
            disableAutoScroll={disableAutoScroll}
            hasMore={hasMore}
            isLoadingMore={isLoadingMore}
            totalCount={totalCount}
            loadedCount={loadedCount}
            onLoadMore={onLoadMore}
          />
        )}
      </div>

      {meetingId && meetingFolderPath && (
        <RetranscribeDialog
          open={showTranscribeNowDialog}
          onOpenChange={setShowTranscribeNowDialog}
          meetingId={meetingId}
          meetingFolderPath={meetingFolderPath}
          onComplete={() => { void onRefetchTranscripts?.(); }}
        />
      )}

      {/* Custom prompt input at bottom of transcript section */}
      {!isRecording && convertedSegments.length > 0 && (
        <div className="p-1 border-t border-gray-200">
          <textarea
            placeholder="Add context for AI summary. For example people involved, meeting overview, objective etc..."
            className="w-full px-3 py-2 border border-gray-200 rounded-md text-sm focus:outline-none focus:ring-1 focus:ring-blue-500 focus:border-blue-500 bg-white shadow-sm min-h-[80px] resize-y"
            value={customPrompt}
            onChange={(e) => onPromptChange(e.target.value)}
          />
        </div>
      )}
    </div>
  );
}
