"""Whisper transcription service."""

from __future__ import annotations

import logging
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.config.settings import Settings, settings
from app.transcription.postprocessing import (
    apply_segment_corrections,
    apply_transcription_corrections,
    load_glossary_terms,
    load_word_corrections,
)
from app.utils.file_io import safe_stem, write_csv, write_json

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: str
    segments: list[dict[str, Any]]
    json_path: Path | None = None
    csv_path: Path | None = None


class WhisperTranscriptionService:
    """Lazy-loading wrapper around OpenAI Whisper."""

    def __init__(self, config: Settings = settings) -> None:
        self.config = config
        self._model: Any | None = None
        self._inference_lock = threading.Lock()

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                import whisper
            except ImportError as exc:
                raise RuntimeError(
                    "openai-whisper is not installed. Run `pip install -r requirements.txt`."
                ) from exc
            logger.info("Loading Whisper model: %s", self.config.whisper_model)
            self._model = whisper.load_model(self.config.whisper_model, device=self.config.whisper_device)
        return self._model

    def transcribe(self, audio_path: Path, language: str | None = None) -> TranscriptionResult:
        return self._run_whisper(audio_path=audio_path, language=language, task="transcribe", persist=True)

    def translate_to_english(self, audio_path: Path, source_language: str | None = None) -> TranscriptionResult:
        """Translate speech audio directly to English with Whisper.

        Whisper's `translate` task is designed for speech-to-English translation.
        For Swedish audio this gives us an English text view without introducing
        a separate text-translation model into the dashboard pipeline.
        """

        return self._run_whisper(audio_path=audio_path, language=source_language, task="translate", persist=False)

    def _run_whisper(
        self,
        audio_path: Path,
        language: str | None,
        task: str,
        persist: bool,
    ) -> TranscriptionResult:
        model = self._load_model()
        # Whisper keeps decoder/key-value cache state during a decode pass. Dash
        # can serve overlapping callbacks if a user clicks Analyze repeatedly,
        # so model inference is serialized to avoid tensor-shape cache errors.
        with self._inference_lock:
            result = model.transcribe(
                str(audio_path),
                language=language or self.config.default_language,
                task=task,
                initial_prompt=self._initial_prompt(language, task),
                temperature=self.config.whisper_temperature,
                beam_size=self.config.whisper_beam_size,
                best_of=self.config.whisper_best_of,
                condition_on_previous_text=self.config.whisper_condition_on_previous_text,
                fp16=False,
            )

        result_language = str(result.get("language") or language or self.config.default_language)
        result_text = str(result.get("text", "")).strip()
        result_segments = list(result.get("segments", []))
        if task == "transcribe":
            corrections = self._word_corrections(result_language)
            result_text = apply_transcription_corrections(result_text, result_language, corrections=corrections)
            result_segments = apply_segment_corrections(result_segments, result_language, corrections=corrections)

        transcription = TranscriptionResult(
            text=result_text,
            language=result_language,
            segments=result_segments,
        )
        if persist:
            return self.persist(transcription, audio_path)
        return transcription

    def _initial_prompt(self, language: str | None, task: str) -> str | None:
        if task == "transcribe" and language == "sv":
            glossary = load_glossary_terms(self.config.swedish_glossary_path)
            if glossary:
                return f"{self.config.whisper_initial_prompt_sv} Prioritera dessa ord: {', '.join(glossary)}."
            return self.config.whisper_initial_prompt_sv
        return None

    def _word_corrections(self, language: str) -> dict[str, str] | None:
        if language == "sv":
            return load_word_corrections(self.config.swedish_corrections_path)
        return None

    def persist(self, result: TranscriptionResult, audio_path: Path) -> TranscriptionResult:
        stem = safe_stem(audio_path.stem)
        json_path = self.config.transcription_dir / f"{stem}_transcription.json"
        csv_path = self.config.transcription_dir / f"{stem}_segments.csv"

        payload = asdict(result)
        payload["json_path"] = str(json_path)
        payload["csv_path"] = str(csv_path)
        write_json(payload, json_path)

        rows = result.segments or [{"start": 0.0, "end": None, "text": result.text}]
        write_csv(rows, csv_path)
        logger.info("Transcription saved to %s and %s", json_path, csv_path)

        return TranscriptionResult(result.text, result.language, result.segments, json_path, csv_path)
