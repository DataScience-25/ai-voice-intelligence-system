"""Realtime microphone transcription scaffold."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class MicrophoneTranscriptionService:
    """Placeholder for streaming microphone capture.

    A production implementation would capture short chunks with sounddevice or
    PyAudio, run voice activity detection, then stream chunks through Whisper or
    a lower-latency speech model.
    """

    def record_chunk(self, seconds: float = 5.0) -> Path:
        raise NotImplementedError(
            f"Microphone recording for {seconds}s is intentionally left as an extension point."
        )

