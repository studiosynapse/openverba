// In-app ASR model guide — numbers from our own WER measurement (round 22, 31-12-2026).
// Full source: docs/modelli-asr-wer.md — data: spikes/wer-bench/outputs/summary.json.
// Measurement: 100 Google FLEURS IT sentences (26.0 min of clean read speech, 2,530 words),
// same 100 files for every model; WER% after identical ref/hypothesis normalization.
// 95% CI bootstrap ±0.7–0.8 pt: differences under ~1 pt are not significant.
// RTF = transcription time / audio duration (lower = faster), CPU 4 threads.
// NB: the internal WER covers ITALIAN only (FLEURS is read speech, not meetings).
// For English and other languages: links to the vendors' official benchmarks (MODEL_GUIDE_LINKS).

export interface ModelGuideRow {
  model: string;
  languages: string;
  modes: string;
  wer: string;
  rtf: string;
  advice: string;
}

export const MODEL_GUIDE_ROWS: ModelGuideRow[] = [
  {
    model: 'Cohere Transcribe 2 Nano',
    languages: '14 languages (EN, IT, FR, DE, ES, PT, EL, NL, PL, ZH, JA, KO, VI, AR)',
    modes: 'Import / Retranscribe',
    wer: '1.98%',
    rtf: '0.039',
    advice: 'Best quality for Italian (set language to Italian); batch only, ~955 MB.',
  },
  {
    model: 'Whisper large-v3-turbo',
    languages: '~99 languages (manual language)',
    modes: 'Live + Import',
    wer: '3.68%',
    rtf: '1.88 (slow on CPU)',
    advice: 'Advanced: only for non-European languages or to force a language.',
  },
  {
    model: 'Parakeet v3',
    languages: '25 European languages (auto-detect)',
    modes: 'Live + Import',
    wer: '4.15%',
    rtf: '0.060',
    advice: 'Default for live: fast and multilingual.',
  },
  {
    model: 'TinyASR',
    languages: 'IT or EN (one package per language)',
    modes: 'Import / Retranscribe',
    wer: '4.78% (IT package)',
    rtf: '0.015 (fastest)',
    advice: 'Tiny (~69 MB): good on slow machines or with little disk space.',
  },
];

export const MODEL_GUIDE_NOTE =
  'WER measured by us on 100 FLEURS IT sentences (26 min of clean read speech, not meetings). For English and other languages: official links below. Details: docs/modelli-asr-wer.md.';

export interface ModelGuideLink {
  label: string;
  url: string;
}

export const MODEL_GUIDE_LINKS: ModelGuideLink[] = [
  { label: 'Cohere Transcribe 2.0 — FLEURS table per language', url: 'https://huggingface.co/CohereLabs/cohere-transcribe-2.0' },
  { label: 'NVIDIA Parakeet TDT 0.6b v3', url: 'https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3' },
  { label: 'TinyASR — benchmark', url: 'https://dkaraush.github.io/tinyasr/benchmark.html' },
  { label: 'TinyASR — model card', url: 'https://huggingface.co/TelegramMessenger/TinyASR' },
  { label: 'Whisper — OpenAI (repo)', url: 'https://github.com/openai/whisper' },
  { label: 'Open ASR Leaderboard (Hugging Face)', url: 'https://huggingface.co/spaces/hf-audio/open_asr_leaderboard' },
];
