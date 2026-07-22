"""Language-specific transcription cleanup.

Speech models sometimes pick a phonetically plausible word that is wrong in the
app's domain. Keep those corrections explicit and language-scoped so they are
easy to review or extend without changing the dashboard.
"""

from __future__ import annotations

import re
import json
from collections.abc import Iterable
from pathlib import Path


SWEDISH_WORD_CORRECTIONS = {
    "run": "rum",
}


def apply_transcription_corrections(text: str, language: str, corrections: dict[str, str] | None = None) -> str:
    """Apply reviewed language-specific word corrections to transcript text."""

    if language != "sv" or not text:
        return text

    replacements = corrections or SWEDISH_WORD_CORRECTIONS
    corrected = text
    for source, target in replacements.items():
        corrected = re.sub(
            rf"\b{re.escape(source)}\b",
            lambda match: _preserve_case(match.group(0), target),
            corrected,
            flags=re.IGNORECASE,
        )
    return corrected


def load_word_corrections(path: Path) -> dict[str, str]:
    """Load custom word corrections from JSON, falling back to built-ins."""

    if not path.exists():
        return SWEDISH_WORD_CORRECTIONS
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Correction file must contain a JSON object: {path}")
    return {str(source): str(target) for source, target in data.items()}


def load_glossary_terms(path: Path) -> list[str]:
    """Load transcription hint terms, ignoring blank lines and comments."""

    if not path.exists():
        return []
    terms = []
    for line in path.read_text(encoding="utf-8").splitlines():
        term = line.strip()
        if term and not term.startswith("#"):
            terms.append(term)
    return terms


def apply_segment_corrections(segments: Iterable[dict], language: str, corrections: dict[str, str] | None = None) -> list[dict]:
    """Return copied Whisper segments with corrected text fields."""

    corrected_segments = []
    for segment in segments:
        corrected_segment = dict(segment)
        if "text" in corrected_segment:
            corrected_segment["text"] = apply_transcription_corrections(
                str(corrected_segment["text"]),
                language,
                corrections=corrections,
            )
        corrected_segments.append(corrected_segment)
    return corrected_segments


def _preserve_case(original: str, replacement: str) -> str:
    if original.isupper():
        return replacement.upper()
    if original[:1].isupper():
        return replacement.capitalize()
    return replacement
