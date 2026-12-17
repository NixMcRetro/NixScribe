<p align="center">
  <img src="assets/NixScribe-master.png" alt="NixScribe app icon" width="140">
</p>

<h1 align="center">NixScribe</h1>
<p align="center"><strong>Your recordings. Your Mac. Your words.</strong></p>

<p align="center">
  <a href="https://github.com/NixMcRetro/NixScribe/issues/27"><img alt="Mac download on hold" src="https://img.shields.io/badge/Mac%20download-on%20hold-7855a6"></a>
  <img alt="Apple silicon" src="https://img.shields.io/badge/macOS-Apple%20silicon-555555">
  <img alt="Local transcription" src="https://img.shields.io/badge/transcription-local-2c875f">
</p>

Turn recordings into words, right on your Mac. NixScribe is a local English transcription app built for Apple silicon. No cloud transcription service required.

## ✨ What's Inside?

- 🎙️ Transcribe audio and video with MLX Whisper.
- 👥 Identify who's speaking with Pyannote or fast FluidAudio Core ML.
- ⚡ Let Apple silicon do the heavy lifting, with automatic fallbacks.
- 📝 Save readable transcripts, timed subtitles, and optional MP3s.
- 🔒 Keep your recordings private and originals untouched.
- 📁 Give every transcription its own dated project folder.

## 🚀 Get Recording

**Apple silicon · Build Target macOS 15.0 · Tested on macOS 27.3**

1. Download **NixScribe for macOS** from the [latest release](https://github.com/NixMcRetro/NixScribe/releases/latest). The same page has the matching **Source and Build Materials** and **SHA-256 Checksums**.
2. Unzip the download and move NixScribe to Applications.
3. Open NixScribe, choose a recording, and press **Start**.

> [!NOTE]
> 🍎 The app is ad hoc signed and unnotarised. Gatekeeper rejected it in our assessment, so macOS may block first launch. You can build locally with the matching **Source and Build Materials**. [Apple’s guide to opening apps safely](https://support.apple.com/en-au/102445)

🧠 First-use models download from their publishers. If Pyannote asks for access, accept the terms for [speaker identification](https://huggingface.co/pyannote/speaker-diarization-community-1) or [CPU speech detection](https://huggingface.co/pyannote/segmentation), as prompted, and save a [Hugging Face read token](https://huggingface.co/settings/tokens) in the app.

## 🍎 Small App. Serious Silicon.

On an M5 Mac, one 83.1-second test recording went from **78 seconds to 14 seconds** with cached models. That's approximately **5.6× faster**.

MLX handles recognition on the GPU. Pyannote GPU is the quality-first speaker identification default; FluidAudio Core ML is available for speed, and Pyannote CPU remains a fallback.

*One short-recording benchmark, not a guarantee. Speaker accuracy and longer recordings are still being evaluated.*

## 📂 Everything in Its Place

```text
~/Documents/NixScribe/
└── 2026-11-25 Interview/
    ├── Interview.txt
    ├── Interview.srt
    └── Interview.mp3
```

Readable words, timed subtitles, and optional audio. No overwriting earlier projects.

## 📦 Releases

- **[v0.3.2](https://github.com/NixMcRetro/NixScribe/releases/tag/v0.3.2)** · Back on the Record with a rebuilt media stack and matching source download.
- **[v0.3.1](https://github.com/NixMcRetro/NixScribe/releases/tag/v0.3.1)** · Archived release. Source and licence downloads for both historical builds.
- **[v0.3.0](https://github.com/NixMcRetro/NixScribe/releases/tag/v0.3.0)** · Archived release. The same historical source and licence downloads.

## 🧭 What's Next?

- **v0.4.0** · Multi-source transcription
- **v0.5.0** · Local AI-assisted reconciliation

## 🛠️ Curious How It Works?

[Technical guide](docs/technical-guide.md) · [Build from source](docs/technical-guide.md#build-from-source) · [Report an issue](https://github.com/NixMcRetro/NixScribe/issues)

Powered by [WhisperX](https://github.com/m-bain/whisperX), [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper), [MLX Whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper), [FluidAudio](https://github.com/FluidInference/FluidAudio), [Pyannote](https://github.com/pyannote/pyannote-audio) and [FFmpeg](https://ffmpeg.org/).

## Licence

NixScribe's original code is available under the [MIT License](LICENSE). Third-party components and downloaded models retain their own terms; see [licensing and redistribution](THIRD-PARTY-NOTICES.md).
