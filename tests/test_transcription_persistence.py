from __future__ import annotations

from app.transcription.service import TranscriptionResult, WhisperTranscriptionService


def test_transcription_persistence(tmp_path, monkeypatch):
    monkeypatch.setenv("TRANSCRIPTION_DIR", str(tmp_path))
    service = WhisperTranscriptionService()
    result = TranscriptionResult(
        text="hello world",
        language="en",
        segments=[{"start": 0.0, "end": 1.0, "text": "hello world"}],
    )

    persisted = service.persist(result, tmp_path / "sample.wav")

    assert persisted.json_path is not None and persisted.json_path.exists()
    assert persisted.csv_path is not None and persisted.csv_path.exists()


def test_translate_to_english_uses_whisper_translate_task(tmp_path):
    class FakeModel:
        def __init__(self) -> None:
            self.calls = []

        def transcribe(self, path, **kwargs):
            self.calls.append((path, kwargs))
            return {
                "text": "What are you doing tonight?",
                "language": "sv",
                "segments": [{"start": 0.0, "end": 1.0, "text": "What are you doing tonight?"}],
            }

    service = WhisperTranscriptionService()
    fake_model = FakeModel()
    service._model = fake_model

    result = service.translate_to_english(tmp_path / "swedish.wav", source_language="sv")

    assert result.text == "What are you doing tonight?"
    assert result.json_path is None
    assert fake_model.calls[0][1]["task"] == "translate"
    assert fake_model.calls[0][1]["language"] == "sv"


def test_swedish_transcription_uses_prompt_and_corrections(tmp_path):
    class FakeModel:
        def __init__(self) -> None:
            self.calls = []

        def transcribe(self, path, **kwargs):
            self.calls.append((path, kwargs))
            return {
                "text": "Jag gillar han som run.",
                "language": "sv",
                "segments": [{"start": 0.0, "end": 1.0, "text": "Jag gillar han som run."}],
            }

    service = WhisperTranscriptionService()
    fake_model = FakeModel()
    service._model = fake_model

    result = service.transcribe(tmp_path / "swedish.wav", language="sv")

    assert result.text == "Jag gillar han som rum."
    assert result.segments[0]["text"] == "Jag gillar han som rum."
    assert fake_model.calls[0][1]["task"] == "transcribe"
    assert "rum" in fake_model.calls[0][1]["initial_prompt"]
    assert fake_model.calls[0][1]["temperature"] == 0
    assert fake_model.calls[0][1]["beam_size"] == 5
    assert fake_model.calls[0][1]["condition_on_previous_text"] is False
