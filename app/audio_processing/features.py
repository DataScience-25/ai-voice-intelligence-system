"""Audio feature extraction examples for speech machine learning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import torch
import torchaudio


@dataclass(frozen=True)
class AudioFeatures:
    mfcc: np.ndarray
    mel_spectrogram: np.ndarray
    spectral_centroid: np.ndarray


class FeatureExtractor:
    """Extract common audio ML features from a waveform.

    MFCCs summarize the spectral envelope in a way that approximates human
    hearing. Spectrograms expose how frequency energy changes over time. These
    representations are useful for classifiers, diarization models, and quality
    diagnostics even when Whisper handles transcription.
    """

    def extract(self, waveform: np.ndarray, sample_rate: int, n_mfcc: int = 13) -> AudioFeatures:
        mfcc = librosa.feature.mfcc(y=waveform, sr=sample_rate, n_mfcc=n_mfcc)
        mel_spectrogram = librosa.feature.melspectrogram(y=waveform, sr=sample_rate, n_mels=64)
        spectral_centroid = librosa.feature.spectral_centroid(y=waveform, sr=sample_rate)
        return AudioFeatures(mfcc=mfcc, mel_spectrogram=mel_spectrogram, spectral_centroid=spectral_centroid)

    def torchaudio_spectrogram(self, audio_path: Path) -> torch.Tensor:
        """Generate a spectrogram tensor with torchaudio for PyTorch workflows."""

        waveform, _ = torchaudio.load(str(audio_path))
        transform = torchaudio.transforms.Spectrogram(n_fft=1024, hop_length=256)
        return transform(waveform)

