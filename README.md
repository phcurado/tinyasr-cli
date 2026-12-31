# tinyasr-cli

CLI for [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) speech-to-text models. Decodes WAV, OGG/Opus, MP3, FLAC, and M4A/AAC.

## Models

Download a model pack from [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR):

```sh
mkdir -p models
for f in silero_vad.onnx tinylid.bin en-es-it-pt.tzf; do
  curl -fsSL "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/${f}.gz" | gunzip > "models/$f"
done
```

## Usage

Transcribe a file:

```sh
TINYASR_MODELS_DIR=./models tinyasr-cli clip.ogg
```

Run without arguments to read newline-delimited JSON transcription requests on stdin (keeps models loaded across calls).

Environment variables:
- `TINYASR_MODELS_DIR` — directory with `silero_vad.onnx`, `*.tzf` packs, and optional `tinylid.bin` / `tinypar.tpar` (default: `models`)
- `TINYASR_LANG` — force a language code instead of auto-detecting
- `TINYASR_THREADS` — worker threads (default: `min(cpus, 4)`)
