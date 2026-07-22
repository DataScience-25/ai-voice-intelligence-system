"""Speaker diarization extension point.

Production diarization commonly uses pyannote.audio or cloud speech APIs with
speaker labels. This placeholder keeps the interface explicit without adding a
heavy model dependency to the starter project.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SpeakerTurn:
    speaker: str
    start: float
    end: float
    text: str


class SpeakerDiarizationService:
    def label_segments(self, segments: list[dict]) -> list[SpeakerTurn]:
        return [
            SpeakerTurn(
                speaker="Speaker 1",
                start=float(segment.get("start", 0.0)),
                end=float(segment.get("end", 0.0)),
                text=str(segment.get("text", "")).strip(),
            )
            for segment in segments
        ]

