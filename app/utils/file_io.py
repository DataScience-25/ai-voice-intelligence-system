"""File persistence helpers for JSON, CSV, and uploaded files."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd


SUPPORTED_AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg"}


def ensure_directories(paths: list[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def safe_stem(filename: str) -> str:
    stem = Path(filename).stem.strip().replace(" ", "_")
    return "".join(ch for ch in stem if ch.isalnum() or ch in {"_", "-"}) or f"audio_{uuid4().hex[:8]}"


def save_upload(contents: str, filename: str, output_dir: Path) -> Path:
    """Decode a Dash upload payload and persist it to disk."""

    output_dir.mkdir(parents=True, exist_ok=True)
    if "," not in contents:
        raise ValueError("Upload content is not a valid data URL")

    _, encoded = contents.split(",", 1)
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_AUDIO_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_AUDIO_SUFFIXES))
        raise ValueError(f"Unsupported audio file. Supported formats: {supported}")

    output_path = output_dir / f"{safe_stem(filename)}_{uuid4().hex[:8]}{suffix}"
    output_path.write_bytes(base64.b64decode(encoded))
    return output_path


def write_json(data: dict[str, Any], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def write_csv(rows: list[dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path
