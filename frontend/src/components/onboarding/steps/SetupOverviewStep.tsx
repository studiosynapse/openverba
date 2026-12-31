import React, { useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { Info } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { ModelGuide } from '@/components/ModelGuide';
import { OnboardingContainer } from '../OnboardingContainer';
import { useOnboarding } from '@/contexts/OnboardingContext';
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@/components/ui/tooltip";

interface BuiltInSummaryModel {
  name: string;
  display_name: string;
  size_mb: number;
  description: string;
  status?: { type?: string; progress?: number } | string;
}

export function SetupOverviewStep() {
  const {
    goNext,
    selectedTranscriptionEngine,
    setSelectedTranscriptionEngine,
    skipSummaryDownload,
    setSkipSummaryDownload,
    selectedSummaryModel,
    recommendedSummaryModel,
    setSelectedSummaryModel,
    setSummaryModelDownloaded,
  } = useOnboarding();
  const [isMac, setIsMac] = useState(false);
  const [summaryModels, setSummaryModels] = useState<BuiltInSummaryModel[]>([]);
  const [summaryModelsLoaded, setSummaryModelsLoaded] = useState(false);

  // Round 24: let the user choose the built-in summarization model during setup.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const models = await invoke<BuiltInSummaryModel[]>('builtin_ai_list_models');
        if (!cancelled) setSummaryModels(models);
      } catch (e) {
        console.warn('[SetupOverviewStep] Failed to load summary models:', e);
      } finally {
        if (!cancelled) setSummaryModelsLoaded(true);
      }
    })();
    return () => { cancelled = true; };
  }, []);

  const handleSummaryModelChange = async (name: string) => {
    setSelectedSummaryModel(name);
    try {
      const ready = await invoke<boolean>('builtin_ai_is_model_ready', {
        modelName: name,
        refresh: true,
      });
      setSummaryModelDownloaded(ready);
    } catch (e) {
      console.warn('[SetupOverviewStep] Failed to check summary model readiness:', e);
    }
  };

  const isSummaryModelAvailable = (m: BuiltInSummaryModel) =>
    typeof m.status === 'string' ? m.status === 'Available' : m.status?.type === 'available';
  const activeSummaryModel = selectedSummaryModel || recommendedSummaryModel;

  useEffect(() => {
    const checkPlatform = async () => {
      try {
        const { platform } = await import('@tauri-apps/plugin-os');
        setIsMac(platform() === 'macos');
      } catch (e) {
        setIsMac(navigator.userAgent.includes('Mac'));
      }
    };
    checkPlatform();
  }, []);

  const steps = [
    {
      number: 1,
      type: 'transcription',
      title: 'Download Transcription Engine',
    },
    {
      number: 2,
      type: 'summarization',
      title: 'Download Summarization Engine',
    },
  ];

  const handleContinue = () => {
    goNext();
  };

  return (
    <OnboardingContainer
      title="Setup Overview"
      description="OpenVerba requires that you download the Transcription & Summarization AI models for the software to work."
      step={2}
      totalSteps={isMac ? 4 : 3}
    >
      <div className="flex flex-col items-center space-y-10">
        {/* Steps Card */}
        <div className="w-full max-w-md bg-white rounded-lg border border-gray-200 p-4">
          <div className="space-y-4">
            {steps.map((step, idx) => {
              return (
                <div
                  key={step.number}
                  className={`flex items-start gap-4 p-1`}
                >
                  <div className="flex-1 ml-1">
                    <h3 className="font-medium text-gray-900 flex items-center gap-2">
                        Step {step.number} :  {step.title}

                        {step.type === "summarization" && (
                            <TooltipProvider>
                            <Tooltip>
                                <TooltipTrigger asChild>
                                <button className="text-gray-400 hover:text-gray-600">
                                    <Info className="w-4 h-4" />
                                </button>
                                </TooltipTrigger>
                                <TooltipContent className="max-w-xs text-sm">
                                You can also select external AI providers like OpenAI, Claude, or
                                Ollama for summary generation in settings.
                                </TooltipContent>
                            </Tooltip>
                            </TooltipProvider>
                        )}
                        </h3>
                  </div>
                </div>
              );
            })}
          </div>
        </div>


        {/* Transcription engine choice (round 5): BEFORE any download starts */}
        <div className="w-full max-w-md bg-white rounded-lg border border-gray-200 p-4 space-y-3">
          <h3 className="font-medium text-gray-900">Transcription engine</h3>
          <label className="flex items-start gap-2 cursor-pointer">
            <input
              type="radio"
              name="transcription-engine"
              checked={selectedTranscriptionEngine === 'parakeet'}
              onChange={() => setSelectedTranscriptionEngine('parakeet')}
              className="mt-1"
            />
            <span>
              <span className="font-medium text-gray-800">⚡ Parakeet</span>
              <span className="block text-xs text-muted-foreground">
                Recommended: fast, multilingual auto-detection (~670 MB download).
              </span>
            </span>
          </label>
          <label className="flex items-start gap-2 cursor-pointer">
            <input
              type="radio"
              name="transcription-engine"
              checked={selectedTranscriptionEngine === 'cohere'}
              onChange={() => setSelectedTranscriptionEngine('cohere')}
              className="mt-1"
            />
            <span>
              <span className="font-medium text-gray-800">🎙 Cohere Transcribe 2 Nano (450M)</span>
              <span className="block text-xs text-muted-foreground">
                Batch imports/retranscription only, explicit/auto language (~955 MB download).
              </span>
            </span>
          </label>
          <label className="flex items-start gap-2 cursor-pointer">
            <input
              type="radio"
              name="transcription-engine"
              checked={selectedTranscriptionEngine === 'tinyasr'}
              onChange={() => setSelectedTranscriptionEngine('tinyasr')}
              className="mt-1"
            />
            <span>
              <span className="font-medium text-gray-800">🎙 TinyASR Zipformer IT (INT8)</span>
              <span className="block text-xs text-muted-foreground">
                Batch imports/retranscription only, language fixed by model (IT download ~52 MB; EN variant selectable later in Transcript Settings).
              </span>
            </span>
          </label>
        </div>

        {/* Round 24: summarization model choice (built-in AI) */}
        <div className="w-full max-w-md bg-white rounded-lg border border-gray-200 p-4 space-y-3">
          <h3 className="font-medium text-gray-900">Summarization model</h3>
          <p className="text-xs text-muted-foreground">
            Built-in AI runs locally. The recommended model for this machine is preselected; pick another if you prefer.
          </p>
          <div className="space-y-2">
            {summaryModels.map((m) => (
              <label key={m.name} className="flex items-start gap-2 cursor-pointer">
                <input
                  type="radio"
                  name="summary-model"
                  checked={activeSummaryModel === m.name}
                  onChange={() => handleSummaryModelChange(m.name)}
                  className="mt-1"
                />
                <span>
                  <span className="font-medium text-gray-800">
                    {m.display_name}
                    {m.name === recommendedSummaryModel ? ' (Recommended)' : ''}
                  </span>
                  <span className="block text-xs text-muted-foreground">
                    {m.description} (~{Math.round(m.size_mb)} MB{isSummaryModelAvailable(m) ? ' · already downloaded' : ''})
                  </span>
                </span>
              </label>
            ))}
            {summaryModelsLoaded && summaryModels.length === 0 && (
              <p className="text-xs text-muted-foreground">
                Could not load the model list. The recommended model will be used.
              </p>
            )}
            {!summaryModelsLoaded && (
              <p className="text-xs text-muted-foreground">Loading summary models…</p>
            )}
          </div>
          <label className="flex items-start gap-2 cursor-pointer pt-1 border-t border-gray-100">
            <input
              type="checkbox"
              checked={skipSummaryDownload}
              onChange={(e) => setSkipSummaryDownload(e.target.checked)}
              className="mt-1"
            />
            <span className="text-sm text-gray-700">
              Download the Summary model later
              <span className="block text-xs text-muted-foreground">
                You can enable summaries anytime from Settings; the model downloads then.
              </span>
            </span>
          </label>
        </div>

        {/* Round 23: guida modelli anche nel setup iniziale (WER IT, lingue, link ufficiali) */}
        <div className="w-full max-w-md">
          <ModelGuide />
        </div>

        {/* CTA Section */}
        <div className="w-full max-w-xs space-y-4">
          <Button
            onClick={handleContinue}
            className="w-full h-11 bg-gray-900 hover:bg-gray-800 text-white"
          >
            Let's Go
          </Button>
          <div className="text-center">
            <a
              href="https://github.com/studiosynapse/openverba/issues"
              target="_blank"
              rel="noopener noreferrer"
              className="text-xs text-gray-600 hover:underline"
            >
              Report issues on GitHub
            </a>
          </div>
        </div>
      </div>
    </OnboardingContainer>
  );
}
