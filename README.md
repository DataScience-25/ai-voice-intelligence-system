# AI Voice Intelligence System

Python 3.11 project for analyzing speech audio with an end-to-end ML pipeline:
upload audio, preprocess it, transcribe with OpenAI Whisper, run NLP analysis,
and inspect the results in a Dash + Plotly dashboard.

## Features

- Audio uploads: `.wav`, `.mp3`, `.m4a`, `.aac`, `.flac`, and `.ogg`
- Audio preprocessing: format conversion, silence trimming, light noise reduction, amplitude normalization
- Whisper transcription with reusable service class and language selection for English and Swedish
- English translation display for Swedish and other non-English transcriptions using Whisper
- Swedish transcription hints, beam-search decoding, and editable cleanup rules for common speech-recognition confusions
- JSON and CSV transcription exports
- Multilingual sentiment analysis with Hugging Face transformers and an English/Swedish lexical fallback
- Keyword extraction with TF-IDF and Swedish-aware stop word filtering
- Text summarization with transformers and an extractive fallback
- Word frequency analysis with pandas
- Waveform visualization and NLP panels in Dash
- MFCC and spectrogram feature extraction examples for audio ML workflows
- Optional FastAPI endpoint
- Speaker diarization and realtime microphone extension points
- Unit tests and a validation script

## Architecture

```text
project_root/
├── app/
│   ├── api/                  # Optional FastAPI REST interface
│   ├── audio_processing/     # Loading, conversion, preprocessing, ML audio features
│   ├── config/               # Environment-driven settings
│   ├── dashboard/            # Dash UI and callbacks
│   ├── nlp/                  # Sentiment, keywords, summarization, word frequency
│   ├── realtime/             # Microphone transcription scaffold
│   ├── transcription/        # Whisper service and persistence
│   └── utils/                # Logging and file helpers
├── data/
│   ├── raw/
│   ├── processed/
│   ├── transcriptions/
│   └── reports/
├── models/
├── notebooks/
├── scripts/
├── tests/
├── requirements.txt
└── main.py
```

The UI is deliberately thin: it accepts uploads, calls service classes, and
renders results. Audio ML logic, transcription, and NLP live in separate modules
so they can be tested, reused by the REST API, or replaced with production
services later.

## Setup

Install Python 3.11, then create a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Whisper and pydub need FFmpeg available on your system:

```bash
brew install ffmpeg
```

On Linux, install FFmpeg with your package manager.

## Run The Dashboard

```bash
source .venv/bin/activate
python main.py
```

Open [http://127.0.0.1:8050](http://127.0.0.1:8050), upload an audio file,
choose a language, and click **Analyze**. Use `Swedish` for Swedish audio or
set `DEFAULT_LANGUAGE=sv` in `.env` if Swedish is your normal workflow.

The first transcription run downloads the configured Whisper model. The first
sentiment or summarization run may download Hugging Face model weights.

## Optional REST API

```bash
source .venv/bin/activate
uvicorn app.api.server:api --host 127.0.0.1 --port 8000
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Analyze audio:

```bash
curl -F "file=@sample.wav" "http://127.0.0.1:8000/analyze?language=sv"
```

## Validation And Tests

Run a lightweight validation that avoids loading Whisper:

```bash
python scripts/validate_install.py
```

Run unit tests:

```bash
pytest
```

The tests cover audio preprocessing, NLP keyword/frequency logic, and
transcription persistence. Full Whisper inference is intentionally left out of
unit tests because it downloads model weights and is slower; use a small sample
audio file for local integration testing.

## ML Pipeline Notes

Audio is converted to mono 16 kHz because speech models commonly expect a stable
sample rate and channel count. Silence trimming reduces inference cost by
removing low-information regions. Normalization improves waveform visualization
and reduces amplitude variance between recordings. The included noise reduction
uses conservative spectral gating; production systems often replace this with a
domain-trained denoiser.

MFCCs and spectrograms are included as examples of audio features used for
classification, speaker recognition, diarization, and quality monitoring. Whisper
itself performs its own learned feature extraction internally, but exposing these
features makes experimentation easier.

## Configuration

Settings are loaded from environment variables, with defaults in
`app/config/defaults.json` and `app/config/settings.py`. Set `CONFIG_FILE` to
point at another JSON configuration file. Environment variables override file
values. Common values:

- `APP_HOST`, `APP_PORT`, `APP_DEBUG`
- `WHISPER_MODEL`, such as `tiny`, `base`, `small`, `medium`, or `large`; `small` is the default because Swedish quality is noticeably better than `base`
- `WHISPER_DEVICE`, such as `cpu`, `cuda`, or `mps`
- `WHISPER_TEMPERATURE`, `WHISPER_BEAM_SIZE`, `WHISPER_BEST_OF`
- `WHISPER_CONDITION_ON_PREVIOUS_TEXT`
- `WHISPER_INITIAL_PROMPT_SV`, Swedish vocabulary hints for Whisper
- `SWEDISH_GLOSSARY_PATH`, a newline-delimited list of Swedish words to hint
- `SWEDISH_CORRECTIONS_PATH`, a JSON object of reviewed transcript replacements
- `DEFAULT_LANGUAGE`, such as `en` or `sv`
- `SENTIMENT_MODEL`, defaults to a multilingual XLM-R sentiment model
- `DATA_DIR`
- `SAMPLE_RATE`

## Future ML Improvements

- Add VAD-based chunking for long calls
- Add pyannote.audio speaker diarization
- Add automatic language detection and per-language NLP model routing
- Fine-tune sentiment models on call-center or domain-specific transcripts
- Add emotion, intent, topic modeling, and compliance classification
- Add confidence scoring and human review workflows
- Store features and transcripts in a database or vector store
- Add streaming transcription with a lower-latency speech model

## Cloud Deployment

For Dash-only deployment, containerize the project and run `python main.py` or a
Gunicorn server around `app.dashboard.app:server`.

For API deployment, expose `uvicorn app.api.server:api`. Use a GPU-enabled
container for faster Whisper inference when available. Store uploaded and
processed audio in object storage such as S3, GCS, or Azure Blob Storage. Put
model weights on a persistent volume or bake a selected model into the image to
avoid cold-start downloads.

Good deployment targets include:

- AWS ECS, EKS, App Runner, or SageMaker endpoints
- Google Cloud Run or GKE
- Azure Container Apps or AKS
- Hugging Face Spaces for demos
- Render, Railway, or Fly.io for CPU-only prototypes
