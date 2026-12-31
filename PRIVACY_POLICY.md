# OpenVerba Privacy Policy

*Last updated: 31 December 2026*

## Our Privacy-First Commitment

OpenVerba is built on the principle that your meeting data should remain private and under your control. This privacy policy explains how OpenVerba (the open-source meeting assistant in this repository) handles data.

## Local-First Processing

- **Meeting transcription**: processed entirely on your device with local speech-recognition models (Parakeet, Whisper, Cohere Transcribe 2 Nano, TinyASR)
- **Speaker diarization**: processed on your device with local models
- **Audio recordings**: stored on your device, never transmitted to external servers
- **Meeting content**: remains on your infrastructure
- **AI summaries**: generated locally by default (built-in local models or Ollama) or through a provider you explicitly configure

Official builds may fetch app assets from openverba.dev.

### Your Data Ownership

- You own all meeting data, transcripts, and recordings
- Data is stored locally on your device
- No vendor lock-in - export your data anytime
- Complete control over data retention and deletion

## Usage Analytics

**OpenVerba does not collect usage analytics.** There is no telemetry, no product analytics and no crash-reporting service built into this application, and no analytics provider is configured. The application does not send usage events anywhere.

In particular, OpenVerba never collects:

- Meeting content, transcripts, or recordings
- Personal information or identifiable data
- File names, meeting titles, or metadata
- Audio data or voice patterns
- Participant names or contact information
- LLM conversations or AI-generated content

If an analytics component exists in the source tree for historical reasons (inherited from the upstream project), it is shipped disabled and unconfigured in OpenVerba.

## Third-Party Services

OpenVerba itself contacts no third-party service. Network access happens only when you choose to use a feature that needs it:

### Model Downloads

Model weights (speech recognition, diarization, summarization) are downloaded from their public hosting locations (for example Hugging Face, GitHub Releases, sherpa-onnx releases) the first time you select them. The downloaded files are verified against pinned hashes.

### LLM Providers (Optional)

If you configure an external LLM provider for summaries:
- **Anthropic Claude**: subject to Anthropic's privacy policy
- **Groq**: subject to Groq's privacy policy
- Other OpenAI-compatible endpoints: subject to the privacy policy of the provider you configure
- **Local Ollama**: processed entirely on your device

### Update Checks

The "Check for Updates" button opens the project's GitHub Releases page in your browser. OpenVerba does not send background update requests.

## Your Privacy Rights

### Data Control

- **Access**: view all data stored locally on your device
- **Export**: export your data in standard formats
- **Delete**: remove all data from your device

### Transparency

- **Open source**: the complete implementation is available for review in this repository
- **No tracking**: no hidden data collection or tracking
- **Questions**: contact us for any privacy-related concern

## Data Security

- Data stays on your device and is protected by your operating system's file permissions and disk encryption
- No transmission of sensitive meeting data
- Full source code available for security review

## Changes to This Policy

Material changes to this policy will be recorded in this document in the GitHub repository and noted in release notes for application updates.

## Contact Us

For privacy-related questions or concerns:

- **GitHub Issues**: [studiosynapse/openverba issues](https://github.com/studiosynapse/openverba/issues)
- **Email**: contacts@openverba.dev

## Open Source Commitment

OpenVerba is released under the MIT License. You can review the complete privacy implementation, modify data handling to meet your requirements, self-host and contribute to privacy improvements.

---

*This privacy policy applies to OpenVerba. OpenVerba is based on Meetily by Zackriya Solutions (MIT License) and is not affiliated with or endorsed by the upstream project.*
