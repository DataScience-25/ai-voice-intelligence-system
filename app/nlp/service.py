"""NLP analysis services for transcribed speech."""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from app.config.settings import Settings, settings

logger = logging.getLogger(__name__)


SWEDISH_STOP_WORDS = {
    "alla",
    "allt",
    "att",
    "av",
    "blev",
    "bli",
    "blir",
    "blivit",
    "de",
    "dem",
    "den",
    "denna",
    "deras",
    "dess",
    "det",
    "detta",
    "dig",
    "din",
    "dina",
    "dit",
    "ditt",
    "du",
    "där",
    "efter",
    "eller",
    "en",
    "ett",
    "från",
    "för",
    "ha",
    "hade",
    "han",
    "hans",
    "har",
    "hon",
    "honom",
    "hur",
    "här",
    "i",
    "inte",
    "jag",
    "ju",
    "kan",
    "man",
    "med",
    "men",
    "mig",
    "min",
    "mina",
    "mitt",
    "mot",
    "mycket",
    "ni",
    "nu",
    "när",
    "någon",
    "något",
    "och",
    "om",
    "oss",
    "på",
    "samma",
    "sedan",
    "sig",
    "sin",
    "sina",
    "sitt",
    "ska",
    "skulle",
    "som",
    "så",
    "till",
    "under",
    "upp",
    "ut",
    "utan",
    "vad",
    "var",
    "vara",
    "varit",
    "vem",
    "vi",
    "vid",
    "vilka",
    "vilken",
    "vilket",
    "än",
    "är",
    "åt",
    "över",
}


@dataclass(frozen=True)
class NLPAnalysis:
    sentiment: dict[str, Any]
    keywords: list[dict[str, float]]
    summary: str
    word_frequencies: list[dict[str, int]]


class NLPService:
    """Lazy Hugging Face NLP pipelines plus lightweight sklearn analytics."""

    def __init__(self, config: Settings = settings) -> None:
        self.config = config
        self._sentiment_pipeline: Any | None = None
        self._summarizer: Any | None = None

    def analyze(self, text: str, language: str = "en") -> NLPAnalysis:
        clean_text = text.strip()
        if not clean_text:
            return NLPAnalysis(
                sentiment={"label": "NEUTRAL", "score": 0.0},
                keywords=[],
                summary="",
                word_frequencies=[],
            )

        return NLPAnalysis(
            sentiment=self.sentiment(clean_text, language=language),
            keywords=self.extract_keywords(clean_text, language=language),
            summary=self.summarize(clean_text),
            word_frequencies=self.word_frequency(clean_text, language=language),
        )

    def sentiment(self, text: str, language: str = "en") -> dict[str, Any]:
        try:
            if self._sentiment_pipeline is None:
                from transformers import pipeline

                self._sentiment_pipeline = pipeline("sentiment-analysis", model=self.config.sentiment_model)
            result = dict(self._sentiment_pipeline(text[:4000])[0])
            return self._normalize_sentiment_label(result)
        except Exception as exc:  # noqa: BLE001 - dashboards should degrade gracefully.
            logger.warning("Sentiment model unavailable, using lexical fallback: %s", exc)
            return self._lexical_sentiment(text, language=language)

    def extract_keywords(self, text: str, top_n: int = 12, language: str = "en") -> list[dict[str, float]]:
        vectorizer = TfidfVectorizer(
            stop_words=list(self._stop_words(language)),
            token_pattern=r"(?u)\b[\wåäöÅÄÖ]{2,}\b",
            ngram_range=(1, 2),
            max_features=100,
        )
        try:
            matrix = vectorizer.fit_transform([text])
        except ValueError:
            return []
        features = vectorizer.get_feature_names_out()
        scores = matrix.toarray()[0]
        ranked = sorted(zip(features, scores), key=lambda item: item[1], reverse=True)
        return [{"keyword": term, "score": round(float(score), 4)} for term, score in ranked[:top_n] if score > 0]

    def summarize(self, text: str) -> str:
        words = text.split()
        if len(words) < 60:
            return text

        try:
            if self._summarizer is None:
                from transformers import pipeline

                self._summarizer = pipeline("summarization", model=self.config.summarization_model)
            max_length = min(130, max(35, len(words) // 2))
            return str(self._summarizer(text[:6000], max_length=max_length, min_length=25, do_sample=False)[0]["summary_text"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Summarization model unavailable, using extractive fallback: %s", exc)
            sentences = re.split(r"(?<=[.!?])\s+", text)
            return " ".join(sentences[:3])

    def word_frequency(self, text: str, top_n: int = 20, language: str = "en") -> list[dict[str, int]]:
        stop_words = self._stop_words(language)
        tokens = [
            token.lower()
            for token in re.findall(r"[A-Za-zÅÄÖåäöÉéÜü']+", text)
            if token.lower() not in stop_words and len(token) > 2
        ]
        counts = Counter(tokens).most_common(top_n)
        frame = pd.DataFrame(counts, columns=["word", "count"])
        return frame.to_dict("records")

    @staticmethod
    def _lexical_sentiment(text: str, language: str = "en") -> dict[str, Any]:
        positive = {
            "good",
            "great",
            "excellent",
            "happy",
            "love",
            "useful",
            "success",
            "positive",
            "bra",
            "bättre",
            "bäst",
            "utmärkt",
            "glad",
            "älskar",
            "användbar",
            "framgång",
            "positiv",
            "nöjd",
            "fantastisk",
        }
        negative = {
            "bad",
            "poor",
            "angry",
            "hate",
            "issue",
            "problem",
            "fail",
            "negative",
            "dålig",
            "sämre",
            "sämst",
            "arg",
            "hatar",
            "misslyckas",
            "negativ",
            "ledsen",
            "usel",
        }
        tokens = set(re.findall(r"[a-zåäö]+", text.lower()))
        score = len(tokens & positive) - len(tokens & negative)
        if score > 0:
            return {"label": "POSITIVE", "score": min(0.99, 0.55 + score * 0.1)}
        if score < 0:
            return {"label": "NEGATIVE", "score": min(0.99, 0.55 + abs(score) * 0.1)}
        return {"label": "NEUTRAL", "score": 0.5}

    @staticmethod
    def _stop_words(language: str) -> set[str]:
        if language == "sv":
            return set(ENGLISH_STOP_WORDS) | SWEDISH_STOP_WORDS
        return set(ENGLISH_STOP_WORDS)

    @staticmethod
    def _normalize_sentiment_label(result: dict[str, Any]) -> dict[str, Any]:
        label = str(result.get("label", "NEUTRAL")).upper()
        label_map = {
            "LABEL_0": "NEGATIVE",
            "LABEL_1": "NEUTRAL",
            "LABEL_2": "POSITIVE",
            "1 STAR": "NEGATIVE",
            "2 STARS": "NEGATIVE",
            "3 STARS": "NEUTRAL",
            "4 STARS": "POSITIVE",
            "5 STARS": "POSITIVE",
        }
        result["label"] = label_map.get(label, label)
        return result
