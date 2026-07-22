"""Audio loading and preprocessing pipeline.

The preprocessing steps mirror a common speech ML workflow:
- convert input to a consistent mono sample rate so downstream models receive a
  stable tensor shape;
- trim long leading/trailing silence to reduce wasted inference time;
- apply light spectral noise suppression for steady background noise;
- normalize amplitude to improve visualizations and model robustness.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from pydub import AudioSegment

from app.config.settings import Settings, settings
from app.utils.file_io import SUPPORTED_AUDIO_SUFFIXES

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProcessedAudio:
    source_path: Path
    processed_path: Path
    waveform: np.ndarray
    sample_rate: int
    duration_seconds: float


class AudioProcessor:
    """Reusable audio preprocessing service."""

    def __init__(self, config: Settings = settings) -> None:
        self.config = config

    def preprocess(self, audio_path: Path) -> ProcessedAudio:
        """Load, denoise, normalize, trim, and save an audio file as WAV."""

        audio_path = Path(audio_path)
        wav_path = self._ensure_wav(audio_path)
        waveform, sample_rate = librosa.load(wav_path, sr=self.config.sample_rate, mono=True)

        if waveform.size == 0:
            raise ValueError(f"Audio file is empty: {audio_path}")

        waveform = self._trim_silence(waveform)
        waveform = self._reduce_noise(waveform)
        waveform = self._normalize(waveform)

        output_path = self.config.processed_audio_dir / f"{audio_path.stem}_processed.wav"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(output_path, waveform, self.config.sample_rate)

        duration = float(len(waveform) / self.config.sample_rate)
        logger.info("Processed audio saved to %s", output_path)
        return ProcessedAudio(audio_path, output_path, waveform, self.config.sample_rate, duration)

    def _ensure_wav(self, audio_path: Path) -> Path:
        """Convert compressed audio to temporary WAV because many audio ML tools expect PCM."""

        if audio_path.suffix.lower() == ".wav":
            return audio_path
        if audio_path.suffix.lower() not in SUPPORTED_AUDIO_SUFFIXES:
            raise ValueError(f"Unsupported audio format: {audio_path.suffix}")

        converted_path = self.config.processed_audio_dir / f"{audio_path.stem}_source.wav"
        converted_path.parent.mkdir(parents=True, exist_ok=True)
        AudioSegment.from_file(audio_path).export(converted_path, format="wav")
        return converted_path

    def _trim_silence(self, waveform: np.ndarray) -> np.ndarray:
        trimmed, _ = librosa.effects.trim(waveform, top_db=self.config.silence_top_db)
        return trimmed if trimmed.size else waveform

    def _reduce_noise(self, waveform: np.ndarray) -> np.ndarray:
        """Apply light spectral gating using the quietest first half-second as noise.

        This is intentionally conservative. Production deployments often swap in
        a domain-specific denoiser, but this keeps the sample project dependency
        set small while demonstrating the pipeline decision.
        """

        frame_count = max(1, min(len(waveform), self.config.sample_rate // 2))
        noise_floor = float(np.percentile(np.abs(waveform[:frame_count]), 75))
        threshold = noise_floor + self.config.noise_reduction_strength
        cleaned = np.where(np.abs(waveform) < threshold, waveform * 0.35, waveform)
        return cleaned.astype(np.float32)

    @staticmethod
    def _normalize(waveform: np.ndarray) -> np.ndarray:
        peak = float(np.max(np.abs(waveform)))
        if peak <= 1e-8:
            return waveform.astype(np.float32)
        return (waveform / peak * 0.95).astype(np.float32)
