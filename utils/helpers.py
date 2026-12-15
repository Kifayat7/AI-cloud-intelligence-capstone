"""Shared helpers: logging and usage counters.

Counters are stored in results/metrics.json. They contain only numbers (no document
content), so it is safe for them to be shared by everyone using the same deployment.
Anything that could be private (extracted text, names) is kept in the visitor's own
Streamlit session instead, never in this file.
"""
import copy
import json
import logging
import os
import threading
from datetime import datetime

from config.settings import LOG_FILE, METRICS_FILE, RESULTS_DIR

_LOCK = threading.Lock()

DEFAULT_METRICS = {
    "documents_processed": 0,
    "text_analyses": 0,
    "images_recognized": 0,
    "category_counts": {},   # how often each document category was predicted
    "automl_best": None,     # {"algorithm":..., "f1":..., "time":...}
    "edge_demo": None,       # {"model":..., "latency_ms":...}
    "activity_log": [],
}
_COUNTER_KINDS = ("documents_processed", "text_analyses", "images_recognized")


def get_logger(name: str) -> logging.Logger:
    """Logger for console and results/app.log. Never log secrets or document text."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        handlers = [logging.StreamHandler()]
        try:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            handlers.append(logging.FileHandler(LOG_FILE, encoding="utf-8"))
        except OSError:
            pass  # cannot write a log file: console logging only
        for handler in handlers:
            handler.setFormatter(fmt)
            logger.addHandler(handler)
    return logger


def load_metrics() -> dict:
    try:
        if METRICS_FILE.exists():
            data = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
            return {**copy.deepcopy(DEFAULT_METRICS), **data}
    except (json.JSONDecodeError, OSError):
        pass  # corrupt or unreadable: start fresh instead of crashing
    return copy.deepcopy(DEFAULT_METRICS)


def _save_metrics(metrics: dict) -> None:
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        tmp = METRICS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        os.replace(tmp, METRICS_FILE)  # atomic: never leaves a half-written file
    except OSError:
        get_logger("helpers").warning("Could not write metrics file (read-only file system?)")


def record_operation(kind: str, details: dict | None = None) -> None:
    """Add 1 to a counter. `details` is accepted for backward compatibility and ignored."""
    if kind not in _COUNTER_KINDS:
        raise ValueError(f"Unknown operation kind: {kind}")
    with _LOCK:
        metrics = load_metrics()
        metrics[kind] += 1
        metrics["activity_log"].append({"time": datetime.now().isoformat(timespec="seconds"), "type": kind})
        metrics["activity_log"] = metrics["activity_log"][-1000:]
        _save_metrics(metrics)


def set_metric(key: str, value) -> None:
    with _LOCK:
        metrics = load_metrics()
        metrics[key] = value
        _save_metrics(metrics)


def bump_category(category: str) -> None:
    with _LOCK:
        metrics = load_metrics()
        counts = metrics.get("category_counts") or {}
        counts[category] = counts.get(category, 0) + 1
        metrics["category_counts"] = counts
        _save_metrics(metrics)
