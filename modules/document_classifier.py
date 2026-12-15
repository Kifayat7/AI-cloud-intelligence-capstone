"""Document classifier: Invoice / Resume / Receipt / Application Form.

Workflow (the same one ModelArts would automate in the cloud):
  1. load the labelled dataset   2. pre-process text   3. TF-IDF features
  4. train a scikit-learn model  5. predict            6. evaluate   7. save
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC

from config.settings import (
    DOC_CATEGORIES, MODEL_DIR, MODEL_FILE, MODEL_META_FILE, TEST_CSV, TRAIN_CSV,
)
from modules import model_evaluation
from utils.helpers import get_logger

logger = get_logger("classifier")

_EMAIL = re.compile(r"\S+@\S+\.\S+")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_NON_ALNUM = re.compile(r"[^a-z\s]")


def preprocess_text(text: str) -> str:
    """Lower-case, replace emails and numbers with tokens, drop punctuation, squeeze spaces."""
    text = str(text).lower()
    text = _EMAIL.sub(" emailtoken ", text)
    text = _NUM.sub(" numtoken ", text)
    text = _NON_ALNUM.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


# Algorithms available for training and for the AutoML page.
ALGORITHMS = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=2000, C=5.0),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=1),
    # Linear SVM; calibration adds predict_proba so the app can show confidence scores
    "Support Vector Machine": lambda: CalibratedClassifierCV(LinearSVC(C=1.0), cv=3),
    "Naive Bayes": lambda: MultinomialNB(alpha=0.3),
}
DEFAULT_ALGORITHM = "Logistic Regression"


def build_pipeline(algorithm: str = DEFAULT_ALGORITHM) -> Pipeline:
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=preprocess_text, ngram_range=(1, 2), min_df=2,
                                  sublinear_tf=True)),
        ("clf", ALGORITHMS[algorithm]()),
    ])


# ---------------------------------------------------------------- data
def ensure_dataset() -> None:
    """Create the synthetic dataset if the CSV files are missing."""
    if not (TRAIN_CSV.exists() and TEST_CSV.exists()):
        from modules.dataset_builder import write_dataset
        logger.info("Dataset not found; generating it")
        write_dataset()


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_dataset()
    train, test = pd.read_csv(TRAIN_CSV), pd.read_csv(TEST_CSV)
    for name, df in (("train", train), ("test", test)):
        if not {"text", "label"} <= set(df.columns):
            raise ValueError(f"{name}.csv must have 'text' and 'label' columns")
    train["text"], test["text"] = train["text"].fillna("").astype(str), test["text"].fillna("").astype(str)
    return train, test


def dataset_summary() -> dict:
    train, test = load_data()
    return {"train_rows": len(train), "test_rows": len(test),
            "train_counts": train["label"].value_counts().to_dict(),
            "test_counts": test["label"].value_counts().to_dict(),
            "avg_chars": int(train["text"].str.len().mean()),
            "sample": train.sample(4, random_state=1).assign(text=lambda d: d["text"].str.slice(0, 140))}


# ---------------------------------------------------------------- train / save / load
def save_model(pipeline: Pipeline, algorithm: str, metrics: dict, train_seconds: float,
               n_train: int, source: str = "Training page") -> dict:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_FILE)
    meta = {"algorithm": algorithm, "trained_at": datetime.now().isoformat(timespec="seconds"),
            "train_seconds": round(train_seconds, 3), "n_train": n_train, "source": source,
            "data": "synthetic (see dataset/README.md)", "metrics": metrics}
    MODEL_META_FILE.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _model_cache.clear()
    return meta


def train_model(algorithm: str = DEFAULT_ALGORITHM, save: bool = True) -> dict:
    """Train on train.csv, evaluate on test.csv, optionally save. Returns the metadata dict."""
    train, test = load_data()
    pipe = build_pipeline(algorithm)
    started = time.perf_counter()
    pipe.fit(train["text"], train["label"])
    seconds = time.perf_counter() - started
    metrics = model_evaluation.evaluate(pipe, list(test["text"]), list(test["label"]), DOC_CATEGORIES)
    logger.info("Trained %s in %.2fs, test accuracy %.3f", algorithm, seconds, metrics["accuracy"])
    if save:
        return save_model(pipe, algorithm, metrics, seconds, len(train))
    return {"algorithm": algorithm, "train_seconds": seconds, "n_train": len(train), "metrics": metrics}


_model_cache: dict = {}


def load_model() -> Optional[Pipeline]:
    """Load the saved model, or None if there is none (or it cannot be read)."""
    if not MODEL_FILE.exists():
        return None
    stamp = MODEL_FILE.stat().st_mtime
    if _model_cache.get("stamp") == stamp:
        return _model_cache["model"]
    try:
        model = joblib.load(MODEL_FILE)  # only ever load files this app wrote itself
    except Exception:
        logger.exception("Saved model could not be loaded")
        return None
    _model_cache.update(stamp=stamp, model=model)
    return model


def load_meta() -> Optional[dict]:
    try:
        return json.loads(MODEL_META_FILE.read_text(encoding="utf-8")) if MODEL_META_FILE.exists() else None
    except (json.JSONDecodeError, OSError):
        return None


def ensure_model() -> Pipeline:
    """Return the saved model, training the default one first if needed (takes a few seconds)."""
    model = load_model()
    if model is None:
        train_model(DEFAULT_ALGORITHM, save=True)
        model = load_model()
    if model is None:
        raise RuntimeError("The document classifier could not be created.")
    return model


# ---------------------------------------------------------------- prediction
def predict_proba(model: Pipeline, text: str) -> dict:
    probs = model.predict_proba([text])[0]
    return {str(c): float(p) for c, p in zip(model.classes_, probs)}


def classify_document(text: str) -> dict:
    """Classify one document's text. Returns {'category','confidence','probabilities'}."""
    model = ensure_model()
    probs = predict_proba(model, text)
    best = max(probs, key=probs.get)
    return {"category": best, "confidence": round(probs[best], 3),
            "probabilities": dict(sorted(((k, round(v, 3)) for k, v in probs.items()), key=lambda x: -x[1]))}
