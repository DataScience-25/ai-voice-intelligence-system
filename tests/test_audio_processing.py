from __future__ import annotations

import numpy as np
import soundfile as sf

from app.audio_processing.processor import AudioProcessor
from app.config.settings import settings


def test_audio_processor_saves_processed_wav(tmp_path, monkeypatch):
    monkeypatch.setenv("PROCESSED_AUDIO_DIR", str(tmp_path / "processed"))
    processor = AudioProcessor(settings)
    sample_rate = 16_000
    waveform = np.sin(2 * np.pi * 440 * np.linspace(0, 1, sample_rate)).astype(np.float32)
    source = tmp_path / "tone.wav"
    sf.write(source, waveform, sample_rate)

    result = processor.preprocess(source)

    assert result.processed_path.exists()
    assert result.sample_rate == settings.sample_rate
    assert result.duration_seconds > 0

