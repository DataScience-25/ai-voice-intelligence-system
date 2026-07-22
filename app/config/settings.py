"""Application settings loaded from environment variables.

The project avoids hardcoded paths by deriving runtime locations from a single
root directory. Values can be overridden with environment variables or a .env
file loaded by python-dotenv.
"""

from __future__ import annotations

import os
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


load_dotenv()


def _load_file_config() -> dict[str, Any]:
    config_path = Path(os.getenv("CONFIG_FILE", Path(__file__).with_name("defaults.json"))).expanduser()
    if not config_path.exists():
        return {}
    return json.loads(config_path.read_text(encoding="utf-8"))


FILE_CONFIG = _load_file_config()


def _get(name: str, default: Any) -> Any:
    return os.getenv(name, FILE_CONFIG.get(name, default))


def _path_from_env(name: str, default: Path) -> Path:
    return Path(_get(name, str(default))).expanduser().resolve()


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for audio, transcription, NLP, and dashboard."""

    project_root: Path = Path(__file__).resolve().parents[2]
    app_host: str = str(_get("APP_HOST", "127.0.0.1"))
    app_port: int = int(_get("APP_PORT", "8050"))
    debug: bool = str(_get("APP_DEBUG", "false")).lower() == "true"

    whisper_model: str = str(_get("WHISPER_MODEL", "small"))
    whisper_device: str | None = os.getenv("WHISPER_DEVICE") or FILE_CONFIG.get("WHISPER_DEVICE") or None
    whisper_temperature: float = float(_get("WHISPER_TEMPERATURE", "0"))
    whisper_beam_size: int = int(_get("WHISPER_BEAM_SIZE", "5"))
    whisper_best_of: int = int(_get("WHISPER_BEST_OF", "5"))
    whisper_condition_on_previous_text: bool = str(_get("WHISPER_CONDITION_ON_PREVIOUS_TEXT", "false")).lower() == "true"
    whisper_initial_prompt_sv: str = str(_get(
        "WHISPER_INITIAL_PROMPT_SV",
        "Transkribera på svenska. Vanliga svenska ord i ljudet kan vara: jag, gillar, han, hon, som, rum.",
    ))
    swedish_glossary_path: Path = _path_from_env("SWEDISH_GLOSSARY_PATH", Path(__file__).with_name("swedish_glossary.txt"))
    swedish_corrections_path: Path = _path_from_env("SWEDISH_CORRECTIONS_PATH", Path(__file__).with_name("swedish_corrections.json"))
    default_language: str = str(_get("DEFAULT_LANGUAGE", "en"))

    sample_rate: int = int(_get("SAMPLE_RATE", "16000"))
    silence_top_db: int = int(_get("SILENCE_TOP_DB", "28"))
    noise_reduction_strength: float = float(_get("NOISE_REDUCTION_STRENGTH", "0.025"))

    sentiment_model: str = str(_get(
        "SENTIMENT_MODEL",
        "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    ))
    summarization_model: str = str(_get("SUMMARIZATION_MODEL", "facebook/bart-large-cnn"))

    @property
    def data_dir(self) -> Path:
        return _path_from_env("DATA_DIR", self.project_root / "data")

    @property
    def raw_audio_dir(self) -> Path:
        return _path_from_env("RAW_AUDIO_DIR", self.data_dir / "raw")

    @property
    def processed_audio_dir(self) -> Path:
        return _path_from_env("PROCESSED_AUDIO_DIR", self.data_dir / "processed")

    @property
    def transcription_dir(self) -> Path:
        return _path_from_env("TRANSCRIPTION_DIR", self.data_dir / "transcriptions")

    @property
    def reports_dir(self) -> Path:
        return _path_from_env("REPORTS_DIR", self.data_dir / "reports")


settings = Settings()
