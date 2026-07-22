"""FastAPI endpoint for audio intelligence processing."""

from __future__ import annotations

import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.audio_processing.processor import AudioProcessor
from app.config.settings import settings
from app.nlp.service import NLPService
from app.transcription.service import WhisperTranscriptionService
from app.utils.file_io import SUPPORTED_AUDIO_SUFFIXES
from app.utils.logging import configure_logging

configure_logging()
api = FastAPI(title="AI Voice Intelligence System")


@api.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@api.post("/analyze")
def analyze_audio(file: UploadFile = File(...), language: str = settings.default_language) -> dict:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_AUDIO_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_AUDIO_SUFFIXES))
        raise HTTPException(status_code=400, detail=f"Supported formats: {supported}")

    with NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        shutil.copyfileobj(file.file, temp_file)
        temp_path = Path(temp_file.name)

    try:
        processed = AudioProcessor().preprocess(temp_path)
        transcription_service = WhisperTranscriptionService()
        transcription = transcription_service.transcribe(processed.processed_path, language=language)
        english_translation = ""
        if language != "en":
            try:
                english_translation = transcription_service.translate_to_english(
                    processed.processed_path,
                    source_language=language,
                ).text
            except Exception:
                english_translation = ""
        analysis = NLPService().analyze(transcription.text, language=language)
        return {
            "transcription": transcription.text,
            "english_translation": english_translation,
            "language": transcription.language,
            "segments": transcription.segments,
            "nlp": analysis.__dict__,
            "processed_audio": str(processed.processed_path),
        }
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
