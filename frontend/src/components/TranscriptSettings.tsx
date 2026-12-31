import { useState, useEffect } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from './ui/select';
import { Input } from './ui/input';
import { Button } from './ui/button';
import { Label } from './ui/label';
import { Eye, EyeOff, Lock, Unlock } from 'lucide-react';
import { ModelManager } from './WhisperModelManager';
import { ParakeetModelManager } from './ParakeetModelManager';
import { ModelGuide } from './ModelGuide';


export interface TranscriptModelProps {
    provider: 'localWhisper' | 'parakeet' | 'cohere' | 'tinyasr' | 'deepgram' | 'elevenLabs' | 'groq' | 'openai';
    model: string;
    apiKey?: string | null;
}

export interface TranscriptSettingsProps {
    transcriptModelConfig: TranscriptModelProps;
    setTranscriptModelConfig: (config: TranscriptModelProps) => void;
    onModelSelect?: () => void;
}

export function TranscriptSettings({ transcriptModelConfig, setTranscriptModelConfig, onModelSelect }: TranscriptSettingsProps) {
    const [apiKey, setApiKey] = useState<string | null>(transcriptModelConfig.apiKey || null);
    const [showApiKey, setShowApiKey] = useState<boolean>(false);
    const [isApiKeyLocked, setIsApiKeyLocked] = useState<boolean>(true);
    const [isLockButtonVibrating, setIsLockButtonVibrating] = useState<boolean>(false);
    const [uiProvider, setUiProvider] = useState<TranscriptModelProps['provider']>(transcriptModelConfig.provider);
    // Cohere download state (round 10): visible progress/error, never silent.
    const [cohereDownloading, setCohereDownloading] = useState(false);
    const [cohereProgress, setCohereProgress] = useState(0);
    const [cohereError, setCohereError] = useState<string | null>(null);
    const [cohereDownloaded, setCohereDownloaded] = useState<boolean | null>(null);
    // TinyASR download state (round 21): per-model Available/Missing, visible progress/error, never silent.
    const [tinyAsrDownloading, setTinyAsrDownloading] = useState(false);
    const [tinyAsrProgress, setTinyAsrProgress] = useState(0);
    const [tinyAsrError, setTinyAsrError] = useState<string | null>(null);
    const [tinyAsrStatus, setTinyAsrStatus] = useState<Record<string, 'Available' | 'Missing'>>({});
    const tinyAsrCatalog = [
        { name: 'tinyasr-it-int8', label: 'TinyASR Zipformer IT (INT8)', size_mb: 52.5 },
        { name: 'tinyasr-en-int8', label: 'TinyASR Zipformer EN (INT8)', size_mb: 52.4 },
    ];
    const selectedTinyAsrModel = transcriptModelConfig.provider === 'tinyasr'
        && tinyAsrCatalog.some((m) => m.name === transcriptModelConfig.model)
        ? transcriptModelConfig.model
        : 'tinyasr-it-int8';
    const selectedTinyAsrInfo = tinyAsrCatalog.find((m) => m.name === selectedTinyAsrModel) || tinyAsrCatalog[0];
    const selectedTinyAsrAvailable = tinyAsrStatus[selectedTinyAsrModel] === 'Available';

    useEffect(() => {
        if (uiProvider !== 'tinyasr') return;
        let unlisten: (() => void) | undefined;
        let cancelled = false;
        (async () => {
            try {
                const models = await invoke<{ name: string; status: string }[]>('tinyasr_get_available_models');
                if (!cancelled) {
                    const next: Record<string, 'Available' | 'Missing'> = {};
                    models.forEach((m) => { next[m.name] = m.status === 'Available' ? 'Available' : 'Missing'; });
                    setTinyAsrStatus(next);
                }
            } catch {
                if (!cancelled) setTinyAsrStatus({ 'tinyasr-it-int8': 'Missing', 'tinyasr-en-int8': 'Missing' });
            }
            try {
                unlisten = await listen<{ modelName?: string; progress?: number; status?: string }>(
                    'tinyasr-model-download-progress',
                    (event) => {
                        const p = event.payload?.progress;
                        if (typeof p === 'number') setTinyAsrProgress(p);
                        if (event.payload?.status === 'completed' && event.payload?.modelName) {
                            const finished = event.payload.modelName;
                            setTinyAsrProgress(100);
                            setTinyAsrStatus((prev) => ({ ...prev, [finished]: 'Available' }));
                        }
                    }
                );
            } catch { /* progress listener optional */ }
        })();
        return () => { cancelled = true; unlisten?.(); };
    }, [uiProvider]);

    const handleTinyAsrDownload = async () => {
        if (tinyAsrDownloading) return;
        setTinyAsrDownloading(true);
        setTinyAsrError(null);
        setTinyAsrProgress(0);
        try {
            await invoke('tinyasr_download_model', { modelName: selectedTinyAsrModel });
            setTinyAsrStatus((prev) => ({ ...prev, [selectedTinyAsrModel]: 'Available' }));
            setTinyAsrProgress(100);
        } catch (e) {
            setTinyAsrError(typeof e === 'string' ? e : 'TinyASR download failed. Please check your connection and try again.');
            console.error('TinyASR download failed:', e);
        } finally {
            setTinyAsrDownloading(false);
        }
    };

    const handleTinyAsrModelSelect = (modelName: string) => {
        setTranscriptModelConfig({
            ...transcriptModelConfig,
            provider: 'tinyasr',
            model: modelName
        });
    };

    useEffect(() => {
        if (uiProvider !== 'cohere') return;
        let unlisten: (() => void) | undefined;
        let cancelled = false;
        (async () => {
            try {
                const models = await invoke<{ status: string }[]>('cohere_get_available_models');
                if (!cancelled) setCohereDownloaded(models.some((m) => m.status === 'Available'));
            } catch {
                if (!cancelled) setCohereDownloaded(false);
            }
            try {
                unlisten = await listen<{ progress?: number; status?: string }>(
                    'cohere-model-download-progress',
                    (event) => {
                        const p = event.payload?.progress;
                        if (typeof p === 'number') setCohereProgress(p);
                        if (event.payload?.status === 'completed') {
                            setCohereDownloading(false);
                            setCohereProgress(100);
                            setCohereDownloaded(true);
                        }
                    }
                );
            } catch { /* progress listener optional */ }
        })();
        return () => { cancelled = true; unlisten?.(); };
    }, [uiProvider]);

    const handleCohereDownload = async () => {
        if (cohereDownloading) return;
        setCohereDownloading(true);
        setCohereError(null);
        setCohereProgress(0);
        try {
            await invoke('cohere_download_model', { modelName: 'cohere-transcribe-2-nano-int8' });
            setCohereDownloaded(true);
            setCohereProgress(100);
        } catch (e) {
            setCohereError(typeof e === 'string' ? e : 'Cohere download failed. Please check your connection and try again.');
            console.error('Cohere download failed:', e);
        } finally {
            setCohereDownloading(false);
        }
    };

    // Sync uiProvider when backend config changes (e.g., after model selection or initial load)
    useEffect(() => {
        setUiProvider(transcriptModelConfig.provider);
    }, [transcriptModelConfig.provider]);

    useEffect(() => {
        if (transcriptModelConfig.provider === 'localWhisper' || transcriptModelConfig.provider === 'parakeet') {
            setApiKey(null);
        }
    }, [transcriptModelConfig.provider]);

    const fetchApiKey = async (provider: string) => {
        try {

            const data = await invoke('api_get_transcript_api_key', { provider }) as string;

            setApiKey(data || '');
        } catch (err) {
            console.error('Error fetching API key:', err);
            setApiKey(null);
        }
    };
    const modelOptions = {
        localWhisper: [], // Model selection handled by ModelManager component
        parakeet: [], // Model selection handled by ParakeetModelManager component
        cohere: [], // Nano model selection handled inline above
        tinyasr: [], // TinyASR IT/EN selection handled in the dedicated panel below
        deepgram: ['nova-2-phonecall'],
        elevenLabs: ['eleven_multilingual_v2'],
        groq: ['llama-3.3-70b-versatile'],
        openai: ['gpt-4o'],
    };
    const requiresApiKey = transcriptModelConfig.provider === 'deepgram' || transcriptModelConfig.provider === 'elevenLabs' || transcriptModelConfig.provider === 'openai' || transcriptModelConfig.provider === 'groq';

    const handleInputClick = () => {
        if (isApiKeyLocked) {
            setIsLockButtonVibrating(true);
            setTimeout(() => setIsLockButtonVibrating(false), 500);
        }
    };

    const handleWhisperModelSelect = (modelName: string) => {
        // Always update config when model is selected, regardless of current provider
        // This ensures the model is set when user switches back
        setTranscriptModelConfig({
            ...transcriptModelConfig,
            provider: 'localWhisper', // Ensure provider is set correctly
            model: modelName
        });
        // Close modal after selection
        if (onModelSelect) {
            onModelSelect();
        }
    };

    const handleCohereModelSelect = (modelName: string) => {
        setTranscriptModelConfig({
            ...transcriptModelConfig,
            provider: 'cohere',
            model: modelName
        });
        if (onModelSelect) {
            onModelSelect();
        }
    };

    const handleParakeetModelSelect = (modelName: string) => {
        // Always update config when model is selected, regardless of current provider
        // This ensures the model is set when user switches back
        setTranscriptModelConfig({
            ...transcriptModelConfig,
            provider: 'parakeet', // Ensure provider is set correctly
            model: modelName
        });
        // Close modal after selection
        if (onModelSelect) {
            onModelSelect();
        }
    };

    return (
        <div>
            <div>
                {/* <div className="flex justify-between items-center mb-4">
                    <h3 className="text-lg font-semibold text-gray-900">Transcript Settings</h3>
                </div> */}
                <div className="space-y-4 pb-6">
                    <div>
                        <Label className="block text-sm font-medium text-gray-700 mb-1">
                            Transcript Model
                        </Label>
                        <div className="flex space-x-2 mx-1">
                            <Select
                                value={uiProvider}
                                onValueChange={(value) => {
                                    const provider = value as TranscriptModelProps['provider'];
                                    setUiProvider(provider);
                                    if (provider === 'cohere') {
                                        handleCohereModelSelect('cohere-transcribe-2-nano-int8');
                                    }
                                    if (provider === 'tinyasr') {
                                        // Keep an existing valid TinyASR model (IT/EN); otherwise default IT.
                                        const current = transcriptModelConfig.provider === 'tinyasr'
                                            && (transcriptModelConfig.model === 'tinyasr-it-int8' || transcriptModelConfig.model === 'tinyasr-en-int8')
                                            ? transcriptModelConfig.model
                                            : 'tinyasr-it-int8';
                                        handleTinyAsrModelSelect(current);
                                    }
                                    if (provider !== 'localWhisper' && provider !== 'parakeet' && provider !== 'cohere' && provider !== 'tinyasr') {
                                        fetchApiKey(provider);
                                    }
                                }}
                            >
                                <SelectTrigger className='focus:ring-1 focus:ring-blue-500 focus:border-blue-500'>
                                    <SelectValue placeholder="Select provider" />
                                </SelectTrigger>
                                <SelectContent>
                                    <SelectItem value="parakeet">⚡ Parakeet (Recommended - Real-time / Accurate)</SelectItem>
                                    <SelectItem value="localWhisper">🏠 Local Whisper (Advanced — other languages)</SelectItem>
                                    <SelectItem value="cohere">🎙 Cohere Transcribe 2 Nano (450M, batch imports)</SelectItem>
                                    <SelectItem value="tinyasr">🎙 TinyASR (batch, per language)</SelectItem>
                                    {/* <SelectItem value="deepgram">☁️ Deepgram (Backup)</SelectItem>
                                    <SelectItem value="elevenLabs">☁️ ElevenLabs</SelectItem>
                                    <SelectItem value="groq">☁️ Groq</SelectItem>
                                    <SelectItem value="openai">☁️ OpenAI</SelectItem> */}
                                </SelectContent>
                            </Select>

                            {uiProvider !== 'localWhisper' && uiProvider !== 'parakeet' && uiProvider !== 'cohere' && uiProvider !== 'tinyasr' && (
                                <Select
                                    value={transcriptModelConfig.model}
                                    onValueChange={(value) => {
                                        const model = value as TranscriptModelProps['model'];
                                        setTranscriptModelConfig({ ...transcriptModelConfig, provider: uiProvider, model });
                                    }}
                                >
                                    <SelectTrigger className='focus:ring-1 focus:ring-blue-500 focus:border-blue-500'>
                                        <SelectValue placeholder="Select model" />
                                    </SelectTrigger>
                                    <SelectContent>
                                        {modelOptions[uiProvider].map((model) => (
                                            <SelectItem key={model} value={model}>{model}</SelectItem>
                                        ))}
                                    </SelectContent>
                                </Select>
                            )}

                        </div>
                    </div>

                    {uiProvider === 'localWhisper' && (
                        <div className="mt-6">
                            <ModelManager
                                selectedModel={transcriptModelConfig.provider === 'localWhisper' ? transcriptModelConfig.model : undefined}
                                onModelSelect={handleWhisperModelSelect}
                                autoSave={true}
                            />
                        </div>
                    )}

                    {uiProvider === 'parakeet' && (
                        <div className="mt-6">
                            <ParakeetModelManager
                                selectedModel={transcriptModelConfig.provider === 'parakeet' ? transcriptModelConfig.model : undefined}
                                onModelSelect={handleParakeetModelSelect}
                                autoSave={true}
                            />
                        </div>
                    )}

                    {uiProvider === 'cohere' && (
                        <div className="mt-6 space-y-2">
                            <p className="text-sm text-gray-700">
                                🎙 Cohere Transcribe 2 Nano (450M) — batch only (Import / Retranscribe), not live recording. Download here or from the Import dialog model menu.
                            </p>
                            {cohereDownloaded ? (
                                <p className="text-sm text-green-600 font-medium">Downloaded ✓</p>
                            ) : (
                                <Button
                                    variant="outline"
                                    size="sm"
                                    onClick={handleCohereDownload}
                                    disabled={cohereDownloading}
                                >
                                    {cohereDownloading ? `Downloading… ${Math.round(cohereProgress)}%` : 'Download Cohere Nano (~955 MB)'}
                                </Button>
                            )}
                            {cohereDownloading && (
                                <div className="w-full bg-gray-200 rounded-full h-2 overflow-hidden">
                                    <div className="bg-blue-600 h-full transition-all" style={{ width: `${Math.min(100, Math.max(0, cohereProgress))}%` }} />
                                </div>
                            )}
                            {cohereError && (
                                <p className="text-sm text-red-600" role="alert">{cohereError}</p>
                            )}
                        </div>
                    )}


                    {uiProvider === 'tinyasr' && (
                        <div className="mt-6 space-y-2">
                            <p className="text-sm text-gray-700">
                                🎙 TinyASR Zipformer — batch only (Import / Retranscribe), not live recording. The language is the one of the chosen model (IT or EN). Download here or from the Import dialog model menu.
                            </p>
                            <Select
                                value={selectedTinyAsrModel}
                                onValueChange={(value) => handleTinyAsrModelSelect(value)}
                            >
                                <SelectTrigger className='focus:ring-1 focus:ring-blue-500 focus:border-blue-500'>
                                    <SelectValue placeholder="Select TinyASR model" />
                                </SelectTrigger>
                                <SelectContent>
                                    {tinyAsrCatalog.map((m) => (
                                        <SelectItem key={m.name} value={m.name}>
                                            {m.label} ({m.size_mb} MB)
                                        </SelectItem>
                                    ))}
                                </SelectContent>
                            </Select>
                            {tinyAsrStatus[selectedTinyAsrModel] === undefined ? (
                                <p className="text-sm text-gray-500">Checking model status…</p>
                            ) : selectedTinyAsrAvailable ? (
                                <p className="text-sm text-green-600 font-medium">Downloaded ✓</p>
                            ) : (
                                <p className="text-sm text-amber-600 font-medium">Not downloaded (Missing)</p>
                            )}
                            {!selectedTinyAsrAvailable && tinyAsrStatus[selectedTinyAsrModel] !== undefined && (
                                <Button
                                    variant="outline"
                                    size="sm"
                                    onClick={handleTinyAsrDownload}
                                    disabled={tinyAsrDownloading}
                                >
                                    {tinyAsrDownloading ? `Downloading… ${Math.round(tinyAsrProgress)}%` : `Download ${selectedTinyAsrInfo.label} (~${Math.round(selectedTinyAsrInfo.size_mb)} MB)`}
                                </Button>
                            )}
                            {tinyAsrDownloading && (
                                <div className="w-full bg-gray-200 rounded-full h-2 overflow-hidden">
                                    <div className="bg-blue-600 h-full transition-all" style={{ width: `${Math.min(100, Math.max(0, tinyAsrProgress))}%` }} />
                                </div>
                            )}
                            {tinyAsrError && (
                                <p className="text-sm text-red-600" role="alert">{tinyAsrError}</p>
                            )}
                        </div>
                    )}

                    {/* Round 5 ASR backend indicator: from the persisted config
                        (provider+model). EP-level backend is not exposed by the
                        engines in this build — Whisper runs CPU (compile-time
                        feature), Parakeet runs the ONNX CPU execution provider. */}
                    {(uiProvider === 'localWhisper' || uiProvider === 'parakeet' || uiProvider === 'cohere' || uiProvider === 'tinyasr') && (
                        <p className="text-xs text-muted-foreground">
                            Active backend: {uiProvider === 'parakeet' ? 'Parakeet' : uiProvider === 'cohere' ? 'Cohere Transcribe 2 Nano (batch)' : uiProvider === 'tinyasr' ? 'TinyASR Zipformer (batch, per language)' : 'Whisper'} · {transcriptModelConfig.model} · CPU in this build
                        </p>
                    )}

                    {/* Round 22 in-app model guide: measured Italian WER (FLEURS IT) + when to use which model. */}
                    <ModelGuide />

                    {requiresApiKey && (
                        <div>
                            <Label className="block text-sm font-medium text-gray-700 mb-1">
                                API Key
                            </Label>
                            <div className="relative mx-1">
                                <Input
                                    type={showApiKey ? "text" : "password"}
                                    className={`pr-24 focus:ring-1 focus:ring-blue-500 focus:border-blue-500 ${isApiKeyLocked ? 'bg-gray-100 cursor-not-allowed' : ''
                                        }`}
                                    value={apiKey || ''}
                                    onChange={(e) => setApiKey(e.target.value)}
                                    disabled={isApiKeyLocked}
                                    onClick={handleInputClick}
                                    placeholder="Enter your API key"
                                />
                                {isApiKeyLocked && (
                                    <div
                                        onClick={handleInputClick}
                                        className="absolute inset-0 flex items-center justify-center bg-gray-100 bg-opacity-50 rounded-md cursor-not-allowed"
                                    />
                                )}
                                <div className="absolute inset-y-0 right-0 pr-1 flex items-center">
                                    <Button
                                        type="button"
                                        variant="ghost"
                                        size="icon"
                                        onClick={() => setIsApiKeyLocked(!isApiKeyLocked)}
                                        className={`transition-colors duration-200 ${isLockButtonVibrating ? 'animate-vibrate text-red-500' : ''
                                            }`}
                                        title={isApiKeyLocked ? "Unlock to edit" : "Lock to prevent editing"}
                                    >
                                        {isApiKeyLocked ? <Lock className="h-4 w-4" /> : <Unlock className="h-4 w-4" />}
                                    </Button>
                                    <Button
                                        type="button"
                                        variant="ghost"
                                        size="icon"
                                        onClick={() => setShowApiKey(!showApiKey)}
                                    >
                                        {showApiKey ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                                    </Button>
                                </div>
                            </div>
                        </div>
                    )}
                </div>
            </div>
        </div >
    )
}








