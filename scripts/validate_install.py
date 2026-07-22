"""Quick project validation script that avoids loading large ML models."""

from __future__ import annotations

import numpy as np

from app.audio_processing.features import FeatureExtractor
from app.nlp.service import NLPService


def main() -> None:
    waveform = np.sin(2 * np.pi * 220 * np.linspace(0, 1, 16_000)).astype(np.float32)
    features = FeatureExtractor().extract(waveform, 16_000)
    analysis = NLPService().analyze("This is a good audio intelligence demo with useful speech analytics.")

    print("MFCC shape:", features.mfcc.shape)
    print("Mel spectrogram shape:", features.mel_spectrogram.shape)
    print("Sentiment:", analysis.sentiment)
    print("Keywords:", analysis.keywords[:3])


if __name__ == "__main__":
    main()

