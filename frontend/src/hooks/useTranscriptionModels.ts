import { useState, useCallback, useRef } from 'react';
import { invoke } from '@tauri-apps/api/core';

export interface RawModelInfo {
  name: string;
  size_mb: number;
  status: 'Available' | 'Missing' | { Downloading: { progress: number } } | { Error: string };
}

export interface ModelOption {
  provider: 'whisper' | 'parakeet' | 'cohere' | 'tinyasr';
  name: string;
  displayName: string;
  size_mb: number;
  /** Round 5: every catalog model is listed (also not-downloaded ones). */
  status: 'available' | 'missing' | 'downloading' | 'error';
  downloaded: boolean;
}

function mapModelStatus(status: RawModelInfo['status']): ModelOption['status'] {
  if (status === 'Available') return 'available';
  if (status === 'Missing') return 'missing';
  if (typeof status === 'object' && 'Downloading' in status) return 'downloading';
  return 'error';
}

interface TranscriptModelConfig {
  provider?: string;
  model?: string;
}

/**
 * Custom hook for fetching and managing transcription models (Whisper and Parakeet).
 *
 * This hook centralizes the model fetching logic that was previously duplicated
 * in ImportAudioDialog and RetranscribeDialog components.
 *
 * @param transcriptModelConfig - User's saved model configuration from context
 * @returns Object containing available models, selected model key, loading state, and fetch function
 */
export function useTranscriptionModels(transcriptModelConfig: TranscriptModelConfig | undefined) {
  const [availableModels, setAvailableModels] = useState<ModelOption[]>([]);
  const [selectedModelKey, setSelectedModelKey] = useState<string>('');
  const [loadingModels, setLoadingModels] = useState(false);
  // Track whether the user has manually changed the model selection
  const userSelectedRef = useRef(false);

  // Wrap setSelectedModelKey to track user-initiated changes
  const setSelectedModelKeyWithTracking = useCallback((key: string) => {
    userSelectedRef.current = true;
    setSelectedModelKey(key);
  }, []);

  const fetchModels = useCallback(async () => {
    setLoadingModels(true);
    const allModels: ModelOption[] = [];

    // Fetch Whisper models (FULL catalog, including not-downloaded ones — round 5:
    // filtering to Available hid every engine the user had not downloaded yet).
    try {
      const whisperModels = await invoke<RawModelInfo[]>('whisper_get_available_models');
      allModels.push(...whisperModels.map((m) => {
        const status = mapModelStatus(m.status);
        return {
          provider: 'whisper' as const,
          name: m.name,
          displayName: `🏠 Whisper (advanced): ${m.name}`,
          size_mb: m.size_mb,
          status,
          downloaded: status === 'available',
        };
      }));
    } catch (err) {
      console.error('Failed to fetch Whisper models:', err);
    }

    // Fetch Parakeet models (full catalog, see above)
    try {
      const parakeetModels = await invoke<RawModelInfo[]>('parakeet_get_available_models');
      allModels.push(...parakeetModels.map((m) => {
        const status = mapModelStatus(m.status);
        return {
          provider: 'parakeet' as const,
          name: m.name,
          displayName: `⚡ Parakeet: ${m.name}`,
          size_mb: m.size_mb,
          status,
          downloaded: status === 'available',
        };
      }));
    } catch (err) {
      console.error('Failed to fetch Parakeet models:', err);
    }
    // Cohere Transcribe 2 Nano (round 9: listed only because the spike on the
    // pinned master sherpa library passes and the batch provider is integrated).
    try {
      const cohereModels = await invoke<RawModelInfo[]>('cohere_get_available_models');
      allModels.push(...cohereModels.map((m) => {
        const status = mapModelStatus(m.status);
        return {
          provider: 'cohere' as const,
          name: m.name,
          displayName: `🎙 Cohere Transcribe 2 Nano (450M): ${m.name}`,
          size_mb: m.size_mb,
          status,
          downloaded: status === 'available',
        };
      }));
    } catch (err) {
      // Round 10: never silently drop Cohere from the catalog. If the backend
      // command is unavailable (e.g. stale binary), still list it as missing;
      // the real error surfaces visibly when the user tries to download.
      console.error('Failed to fetch Cohere models:', err);
      allModels.push({
        provider: 'cohere' as const,
        name: 'cohere-transcribe-2-nano-int8',
        displayName: '🎙 Cohere Transcribe 2 Nano (450M): cohere-transcribe-2-nano-int8',
        size_mb: 955,
        status: 'missing',
        downloaded: false,
      });
    }

    // TinyASR Zipformer IT/EN (round 21: batch provider, per-language models).
    // Never silently drop it from the catalog: if the backend command is
    // unavailable (stale binary) both variants stay listed as missing and the
    // real error surfaces when the user tries to download.
    const tinyAsrDisplay = (name: string) =>
      name === 'tinyasr-en-int8' ? 'TinyASR Zipformer EN (INT8)' : 'TinyASR Zipformer IT (INT8)';
    try {
      const tinyAsrModels = await invoke<RawModelInfo[]>('tinyasr_get_available_models');
      allModels.push(...tinyAsrModels.map((m) => {
        const status = mapModelStatus(m.status);
        return {
          provider: 'tinyasr' as const,
          name: m.name,
          displayName: `🎙 ${tinyAsrDisplay(m.name)}: ${m.name}`,
          size_mb: m.size_mb,
          status,
          downloaded: status === 'available',
        };
      }));
    } catch (err) {
      console.error('Failed to fetch TinyASR models:', err);
      allModels.push(
        {
          provider: 'tinyasr' as const,
          name: 'tinyasr-it-int8',
          displayName: '🎙 TinyASR Zipformer IT (INT8): tinyasr-it-int8',
          size_mb: 52.5,
          status: 'missing',
          downloaded: false,
        },
        {
          provider: 'tinyasr' as const,
          name: 'tinyasr-en-int8',
          displayName: '🎙 TinyASR Zipformer EN (INT8): tinyasr-en-int8',
          size_mb: 52.4,
          status: 'missing',
          downloaded: false,
        },
      );
    }

    setAvailableModels(allModels);

    // Set default model based on user's saved configuration
    const configuredProvider = transcriptModelConfig?.provider || '';
    const configuredModel = transcriptModelConfig?.model || '';

    // Try to match the configured model
    // Note: 'localWhisper' in config maps to 'whisper' provider in model list
    const configuredMatch = allModels.find(
      (m) =>
        (configuredProvider === 'localWhisper' && m.provider === 'whisper' && m.name === configuredModel) ||
        (configuredProvider === 'parakeet' && m.provider === 'parakeet' && m.name === configuredModel) ||
        (configuredProvider === 'cohere' && m.provider === 'cohere' && m.name === configuredModel) ||
        (configuredProvider === 'tinyasr' && m.provider === 'tinyasr' && m.name === configuredModel)
    );

    // Only set default model if user hasn't manually selected one
    if (!userSelectedRef.current) {
      if (configuredMatch) {
        // Use the configured model even when NOT downloaded yet (round 5: never
        // silently replace the user's/onboarding choice with the first entry).
        // The dialogs surface its "Download" state and gate the action button.
        setSelectedModelKey(`${configuredMatch.provider}:${configuredMatch.name}`);
      } else if (allModels.length > 0) {
        // No configured match: prefer the first downloaded model, else first overall.
        const firstAvailable = allModels.find((m) => m.downloaded);
        const fallback = firstAvailable || allModels[0];
        setSelectedModelKey(`${fallback.provider}:${fallback.name}`);
      }
    }

    setLoadingModels(false);
  }, [transcriptModelConfig]);

  // Reset user selection tracking (call when dialog opens fresh)
  const resetSelection = useCallback(() => {
    userSelectedRef.current = false;
  }, []);

  // Download a not-yet-downloaded catalog model through the EXISTING backend
  // commands (same ones used by the model managers), then refresh the list.
  const downloadModelForOption = useCallback(async (option: ModelOption): Promise<void> => {
    if (option.provider === 'whisper') {
      await invoke('whisper_download_model', { modelName: option.name });
    } else if (option.provider === 'cohere') {
      await invoke('cohere_download_model', { modelName: option.name });
    } else if (option.provider === 'tinyasr') {
      await invoke('tinyasr_download_model', { modelName: option.name });
    } else {
      await invoke('parakeet_download_model', { modelName: option.name });
    }
    await fetchModels();
  }, [fetchModels]);

  return {
    availableModels,
    selectedModelKey,
    setSelectedModelKey: setSelectedModelKeyWithTracking,
    loadingModels,
    fetchModels,
    resetSelection,
    downloadModelForOption,
  };
}
