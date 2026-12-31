<div align="center">
  <img src="frontend/src-tauri/icons/icon_128x128.png" width="96" height="96" alt="OpenVerba logo" />
  <h1>OpenVerba</h1>
  <h3>Verba volant, scripta manent</h3>
  <p><strong>Privacy-first AI meeting assistant.</strong> Record, transcribe and summarize meetings entirely on your device.</p>
  <p>
    <a href="https://openverba.dev"><b>Website</b></a> ·
    <a href="https://github.com/studiosynapse/openverba"><b>GitHub</b></a> ·
    <a href="mailto:contacts@openverba.dev"><b>contacts@openverba.dev</b></a>
  </p>
  <p>
    <a href="LICENSE.md"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg" /></a>
    <img alt="Platforms" src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg" />
    <img alt="Built with Tauri" src="https://img.shields.io/badge/built%20with-Tauri%20v2-24C8DB.svg" />
  </p>
</div>

OpenVerba is a free, open-source desktop app for recording meetings, transcribing them locally and generating AI summaries with local models (or a provider you choose). It is a fork of [Meetily](https://github.com/Zackriya-Solutions/meetily) by Zackriya Solutions, used under the MIT License, with a rebrand and a set of new features focused on local speech recognition and offline speaker diarization.

Your recordings, transcripts and meeting data stay on your device. OpenVerba ships with **no analytics and no telemetry**.

---

## Features

### Recording and transcription

- **Meeting capture** — microphone and system audio, live transcription while recording.
- **Multiple local speech-recognition engines** (models are downloaded on demand, verified against pinned hashes, never bundled in the repo):

  | Engine | Where it runs | Notes |
  | --- | --- | --- |
  | **Parakeet TDT 0.6B v3 (INT8)** | Live + batch (default) | Fast, multilingual (European languages) |
  | **Whisper** (advanced) | Live + batch | For languages outside the Parakeet set |
  | **Cohere Transcribe 2 Nano (450M)** | Batch import / retranscription | ~955 MB download |
  | **TinyASR Zipformer (INT8)** | Batch import / retranscription | Italian or English variant |

  Pick the engine during setup (Parakeet, Cohere, TinyASR) or from the transcript settings; Whisper stays available as an advanced option for other languages.

- **Import audio and retranscribe** existing meetings with any batch engine, with a built-in model guide that shows measured accuracy (WER) and official links for languages not benchmarked internally.

### Speaker diarization (offline)

- **Post-meeting speaker labels** from a dedicated Speakers dialog: local segmentation and speaker embeddings, fully on-device.
- **Clustering**: SphereVBx MS is the default (better speaker counts and DER on long recordings); HAC stays selectable and runs automatically as a fallback if SphereVBx fails.
- **Persistent per-meeting speaker renaming**: names are stored per meeting, transcript segments are never rewritten.
- **Diarize before transcription** (default ON for batch import/retranscription): audio is sliced at speaker boundaries before speech recognition, so each segment belongs to a single speaker.

### Summaries and models

- **Built-in local AI** for summaries: choose between Qwen 3.5 (2B / 4B) and Gemma 3 (1B / 4B) during setup; the recommended model for your machine is preselected.
- **Ollama** and external LLM providers as in upstream Meetily.
- **Model downloads** with SHA-256 verification; weights live in the application data directory, not in this repository.

### Accurate Italian benchmark (internal)

Measured on the same 100-sentence subset of FLEURS Italian (2,530 words), identical audio and normalization:

| Model | WER (Italian) |
| --- | --- |
| Cohere Transcribe 2.0 full (benchmark harness, not in the app) | 1.50% |
| Cohere Transcribe 2 Nano (in the app, batch) | 1.98% |
| Whisper large-v3-turbo | 3.68% |
| Parakeet TDT 0.6B v3 | 4.15% |
| TinyASR IT (in the app, batch) | 4.78% |

Methodology: the same 100-sentence FLEURS Italian subset, identical audio and text normalization for every model. English accuracy was not measured internally (check the official model cards for English benchmarks).

---

## Download and install

OpenVerba is built from source at the moment; packaged installers will be published on the [GitHub Releases](https://github.com/studiosynapse/openverba/releases) page. The **Check for Updates** button in the app opens that page.

- **Windows** — MSI / NSIS installer from Releases
- **macOS** — `.dmg` (Apple Silicon and Intel)
- **Linux** — `.deb` and AppImage

## Build from source

Requirements: Node.js + pnpm **9.15.9**, Rust (stable), Tauri prerequisites for your platform, CMake/Ninja, and the first-run sidecar setup described in [docs/BUILDING.md](docs/BUILDING.md#first-run-sidecar-setup) (`llama-helper`, `ffmpeg`).

```bash
cd frontend
pnpm install --frozen-lockfile
pnpm run tauri:dev     # run the desktop app in development
pnpm run tauri:build   # build the installers
```

The live speech pipeline (recording, VAD, live transcription) is unchanged from upstream; details on architecture and native commands are in [docs/architecture.md](docs/architecture.md).

## Architecture

- **Frontend**: Next.js 14 (React 18) + TypeScript, Tailwind CSS; UI in English.
- **Core**: Rust + Tauri v2; SQLite storage; ONNX Runtime for transcription and diarization; sherpa-onnx for batch engines; `llama-helper` sidecar for local summaries.
- **Audio pipeline**: separate mixed-recording and VAD-selected transcription paths, preserved from upstream.

See [docs/architecture.md](docs/architecture.md) for the full picture.

## Differences from upstream Meetily

- Offline speaker diarization with speaker selection, threshold/count controls, provider chain (DirectML/CPU), SphereVBx MS clustering by default.
- Persistent per-meeting speaker renaming.
- Diarize-before-transcription batch mode (default ON).
- Cohere Transcribe 2 Nano and TinyASR Zipformer batch providers.
- Redesigned model selection, model guide with measured WER, setup wizard with engine and summary-model choice.
- Rebrand as OpenVerba (product name, icons, app identifier `dev.openverba.app`, descriptions).
- Analytics removed: no PostHog client configured, no telemetry UI.
- "Check for Updates" points to this repository's GitHub Releases.

## Privacy

OpenVerba processes meeting data locally. No usage analytics, no tracking, no cloud storage. Model downloads and optional LLM providers are the only network features and happen only when you choose to use them.

Read the full [Privacy Policy](PRIVACY_POLICY.md).

## Contributing

Use [GitHub Issues](https://github.com/studiosynapse/openverba/issues) for bug reports and feature requests; focused pull requests against `main` are welcome too. Please never attach private recordings, transcripts or credentials.

## Credits and license

- **OpenVerba** — © 2026 Studio Synapse (OpenVerba modifications), MIT License.
- **Meetily** — © 2024 Zackriya Solutions, MIT License. OpenVerba is based on Meetily; this project is not endorsed by or affiliated with the upstream project.
- **Third-party components** — see [NOTICE](NOTICE) for third-party components and model attributions.
- "Meetily" and other upstream marks remain the property of their owners; their use here is purely factual attribution.

The [LICENSE.md](LICENSE.md) file keeps the original upstream copyright notice and adds the copyright notice for the OpenVerba modifications, as required by the MIT License.
