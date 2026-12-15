"""Natural Language Processing: sentiment, category, keywords, summary, language.

Everything runs locally. Results are produced by models/algorithms, never hard-coded.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache
from typing import Optional

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config.settings import SENTIMENT_MODEL, USE_TRANSFORMERS
from modules.nlp_data import TEXT_CATEGORIES
from utils.helpers import get_logger
from utils.memory import load_exclusive

logger = get_logger("nlp")

LANGUAGE_NAMES = {
    "en": "English", "ur": "Urdu", "hi": "Hindi", "ar": "Arabic", "fr": "French", "de": "German",
    "es": "Spanish", "pt": "Portuguese", "it": "Italian", "nl": "Dutch", "ru": "Russian", "tr": "Turkish",
    "zh-cn": "Chinese (Simplified)", "zh-tw": "Chinese (Traditional)", "ja": "Japanese", "ko": "Korean",
    "fa": "Persian", "bn": "Bengali", "id": "Indonesian", "sv": "Swedish", "pl": "Polish",
}


# ----------------------------------------------------------------------------
# Sentiment
# ----------------------------------------------------------------------------
def _load_transformer_sentiment():
    from transformers import pipeline  # may raise ImportError

    logger.info("Loading sentiment model %s", SENTIMENT_MODEL)
    return pipeline("sentiment-analysis", model=SENTIMENT_MODEL, device=-1)


# Small documented adjustments for business messages. VADER treats politeness words as positive,
# which wrongly makes "Please pay your overdue bill" look positive, and it does not know
# common payment-problem words.
_VADER_ADJUSTMENTS = {
    "please": 0.0, "kindly": 0.0, "thanks": 0.8,
    "overdue": -2.2, "unpaid": -2.0, "delinquent": -2.2, "penalty": -1.8, "penalties": -1.8,
    "arrears": -1.8, "defaulted": -2.2, "suspended": -1.5, "suspension": -1.5, "late": -1.2,
    "delayed": -1.5, "outstanding": -0.5,
}


def _vader_sentiment(text: str) -> dict:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(_VADER_ADJUSTMENTS)
    score = analyzer.polarity_scores(text)["compound"]
    label = "Positive" if score >= 0.05 else "Negative" if score <= -0.05 else "Neutral"
    return {"label": label, "score": round(abs(score), 4), "engine": "VADER lexicon (fallback, with small business-word adjustments)"}


def analyze_sentiment(text: str, use_transformers: bool | None = None) -> dict:
    """Returns {'label','score','engine','note'}.

    Default engine is the lightweight VADER lexicon. If use_transformers is True (or the
    USE_TRANSFORMERS setting is true) a Hugging Face model is used instead (about 250 MB download).
    """
    note = ""
    if USE_TRANSFORMERS if use_transformers is None else use_transformers:
        try:
            clf = load_exclusive("sentiment", _load_transformer_sentiment)
            out = clf(text, truncation=True, max_length=512)[0]
            label = "Positive" if out["label"].upper().startswith("POS") else "Negative"
            return {"label": label, "score": round(float(out["score"]), 4),
                    "engine": f"Hugging Face: {SENTIMENT_MODEL}", "note": ""}
        except ImportError:
            note = "transformers/PyTorch not installed, so the lightweight VADER engine was used."
        except Exception as exc:  # model download blocked, out of memory, ...
            logger.exception("Transformer sentiment failed")
            note = f"The Hugging Face model could not run ({type(exc).__name__}); VADER was used instead."
    else:
        note = ""
    result = _vader_sentiment(text)
    result["note"] = note
    return result


# ----------------------------------------------------------------------------
# Language detection
# ----------------------------------------------------------------------------
def detect_language(text: str) -> dict:
    """Returns {'language','code','confidence','candidates'} or language 'Unknown'."""
    try:
        from langdetect import DetectorFactory, detect_langs
        from langdetect.lang_detect_exception import LangDetectException
    except ImportError:
        return {"language": "Unknown", "code": "", "confidence": 0.0, "candidates": [],
                "note": "langdetect is not installed."}
    DetectorFactory.seed = 0  # make results repeatable
    try:
        langs = detect_langs(text)
    except LangDetectException:
        return {"language": "Unknown", "code": "", "confidence": 0.0, "candidates": [],
                "note": "Not enough text to detect the language."}
    cands = [{"language": LANGUAGE_NAMES.get(str(l.lang), str(l.lang)), "code": str(l.lang),
              "confidence": round(float(l.prob), 3)} for l in langs[:3]]
    top = cands[0]
    return {"language": top["language"], "code": top["code"], "confidence": top["confidence"],
            "candidates": cands, "note": ""}


# ----------------------------------------------------------------------------
# Keywords and summary (pure Python, no model download)
# ----------------------------------------------------------------------------
_EXTRA_STOP = {"please", "dear", "regards", "thanks", "thank", "kindly", "hello", "hi", "sincerely", "just",
               "also", "will", "would", "could", "can", "may", "one", "us", "get", "got", "like", "let"}
_STOP = set(ENGLISH_STOP_WORDS) | _EXTRA_STOP
_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]{2,}")


def _stem(word: str) -> str:
    """Very light plural merge: payments -> payment."""
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def extract_keywords(text: str, top_n: int = 8) -> list[dict]:
    """Rank content words by frequency. Returns [{'keyword','count','score'}]."""
    words = [w.lower() for w in _WORD.findall(text)]
    content = [(i, _stem(w)) for i, w in enumerate(words) if w not in _STOP]
    if not content:
        return []
    counts = Counter(w for _, w in content)
    first_pos = {}
    for i, w in content:
        first_pos.setdefault(w, i)
    ranked = sorted(counts, key=lambda w: (-counts[w], first_pos[w]))[:top_n]
    top = counts[ranked[0]]
    return [{"keyword": w, "count": counts[w], "score": round(counts[w] / top, 3)} for w in ranked]


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 1]


def summarize(text: str, n_sentences: int = 3) -> dict:
    """Extractive summary: keep the highest-scoring sentences, in original order."""
    sentences = _split_sentences(text)
    if len(sentences) <= n_sentences:
        return {"summary": " ".join(sentences), "sentences_in": len(sentences), "sentences_out": len(sentences),
                "method": "Extractive (TF sentence ranking)",
                "note": "Text is already short, so it was returned as is."}
    freq = Counter(_stem(w.lower()) for w in _WORD.findall(text) if w.lower() not in _STOP)
    if not freq:
        return {"summary": " ".join(sentences[:n_sentences]), "sentences_in": len(sentences),
                "sentences_out": n_sentences, "method": "First sentences", "note": "No content words found."}
    peak = max(freq.values())
    scores = []
    for idx, sent in enumerate(sentences):
        toks = [_stem(w.lower()) for w in _WORD.findall(sent) if w.lower() not in _STOP]
        if not toks:
            scores.append((0.0, idx))
            continue
        score = sum(freq[t] / peak for t in toks) / math.sqrt(len(toks))
        if idx == 0:
            score *= 1.2  # the opening sentence usually states the topic
        scores.append((score, idx))
    chosen = sorted(i for _, i in sorted(scores, reverse=True)[:n_sentences])
    return {"summary": " ".join(sentences[i] for i in chosen), "sentences_in": len(sentences),
            "sentences_out": len(chosen), "method": "Extractive (TF sentence ranking)", "note": ""}


# ----------------------------------------------------------------------------
# Text category classifier (trained here on a small labelled dataset)
# ----------------------------------------------------------------------------
MIN_CONFIDENCE = 0.30


@lru_cache(maxsize=1)
def _category_model() -> Pipeline:
    texts, labels = [], []
    for label, examples in TEXT_CATEGORIES.items():
        texts.extend(examples)
        labels.extend([label] * len(examples))
    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")),
        ("clf", LogisticRegression(C=10, max_iter=2000)),
    ])
    model.fit(texts, labels)
    return model


def classify_text(text: str) -> dict:
    """Returns {'category','confidence','probabilities','uncertain'}."""
    model = _category_model()
    probs = model.predict_proba([text])[0]
    classes = list(model.classes_)
    best = max(range(len(classes)), key=lambda i: probs[i])
    confidence = float(probs[best])
    return {
        "category": classes[best],
        "confidence": round(confidence, 3),
        "probabilities": {c: round(float(p), 3) for c, p in sorted(zip(classes, probs), key=lambda x: -x[1])},
        "uncertain": confidence < MIN_CONFIDENCE,
    }


# ----------------------------------------------------------------------------
# Everything at once
# ----------------------------------------------------------------------------
def analyze_text(text: str, summary_sentences: int = 3, top_keywords: int = 8,
                 use_transformers: bool | None = None) -> dict:
    """Run all analyses. Each part is independent: one failure never blocks the others."""
    result: dict = {"characters": len(text), "words": len(text.split())}
    steps = {
        "category": lambda: classify_text(text),
        "sentiment": lambda: analyze_sentiment(text, use_transformers),
        "keywords": lambda: extract_keywords(text, top_keywords),
        "summary": lambda: summarize(text, summary_sentences),
        "language": lambda: detect_language(text),
    }
    errors = {}
    for name, fn in steps.items():
        try:
            result[name] = fn()
        except Exception as exc:
            logger.exception("NLP step failed: %s", name)
            errors[name] = f"{type(exc).__name__}"
            result[name] = None
    result["errors"] = errors
    return result


def flatten_for_csv(result: dict) -> list[tuple[str, str]]:
    """Rows of (field, value) for CSV download."""
    rows: list[tuple[str, str]] = []
    cat, sent, lang = result.get("category"), result.get("sentiment"), result.get("language")
    if cat:
        rows += [("Category", cat["category"]), ("Category confidence", f"{cat['confidence']:.3f}")]
    if sent:
        rows += [("Sentiment", sent["label"]), ("Sentiment score", f"{sent['score']:.3f}"),
                 ("Sentiment engine", sent["engine"])]
    if lang:
        rows += [("Language", lang["language"]), ("Language confidence", f"{lang['confidence']:.3f}")]
    if result.get("keywords"):
        rows.append(("Keywords", ", ".join(k["keyword"] for k in result["keywords"])))
    if result.get("summary"):
        rows.append(("Summary", result["summary"]["summary"]))
    rows += [("Characters", str(result["characters"])), ("Words", str(result["words"]))]
    return rows
