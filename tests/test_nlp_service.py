from __future__ import annotations

from app.nlp.service import NLPService


def test_keyword_and_frequency_analysis():
    service = NLPService()
    text = "Voice analytics helps teams understand voice calls. Voice insights improve support."

    keywords = service.extract_keywords(text, top_n=5)
    frequencies = service.word_frequency(text, top_n=5)

    assert keywords
    assert frequencies[0]["word"] == "voice"


def test_swedish_keyword_and_frequency_analysis():
    service = NLPService()
    text = "Röstsamtal hjälper team att förstå kunder. Röstsamtal ger bättre insikter."

    keywords = service.extract_keywords(text, top_n=5, language="sv")
    frequencies = service.word_frequency(text, top_n=5, language="sv")

    assert keywords
    assert frequencies[0]["word"] == "röstsamtal"


def test_swedish_lexical_sentiment():
    result = NLPService._lexical_sentiment("Det här är en bra och fantastisk lösning.", language="sv")

    assert result["label"] == "POSITIVE"
