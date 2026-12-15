"""Fine-tune the PRETRAINED yolo26n-cls model to recognise document types from page IMAGES.

This is transfer learning: the model already knows general visual features (from ImageNet), and
we only adapt it to four classes (Invoice, Receipt, Resume, Application Form). It is much faster
than training from scratch and needs far less data.

The training data is a synthetic image set (modules/image_dataset.py). Upload-your-own data is
supported through the same folder layout: <root>/train|val|test/<class>/*.png
"""
from __future__ import annotations

import json
import shutil
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

from config.settings import DOC_CATEGORIES, MODEL_DIR, RESULTS_DIR
from modules import image_dataset as idd
from modules import model_evaluation, vision
from utils.helpers import get_logger

logger = get_logger("image_classifier")

IMAGE_MODEL_FILE = MODEL_DIR / "doc_image_classifier.pt"
IMAGE_META_FILE = MODEL_DIR / "doc_image_classifier_meta.json"
RUNS_DIR = RESULTS_DIR / "yolo_runs"

MAX_EPOCHS = 12
MAX_PER_CLASS = 120
_TRAIN_LOCK = threading.Lock()


class ImageModelError(Exception):
    """A problem the user can understand."""


def _label(folder_name: str) -> str:
    return folder_name.replace("_", " ")


# ------------------------------------------------------------------ dataset
def ensure_dataset(train_per_class: int = 60, rebuild: bool = False) -> Path:
    root = idd.IMAGE_DIR
    ok = all((root / s / c).exists() and any((root / s / c).iterdir()) for s in ("train", "val", "test")
             for c in idd.class_folders()) if root.exists() else False
    if rebuild or not ok:
        logger.info("Building the synthetic image dataset (%d per class)", train_per_class)
        idd.build(root, train_per_class=train_per_class)
    return root


def dataset_summary(root: Optional[Path] = None) -> dict:
    root = root or idd.IMAGE_DIR
    counts = {s: {_label(c): len(list((root / s / c).glob("*.png"))) for c in idd.class_folders()}
              for s in ("train", "val", "test") if (root / s).exists()}
    return {"root": str(root), "counts": counts}


# ------------------------------------------------------------------ evaluate / predict
def _load_yolo(path: str):
    YOLO, _ = vision._import_yolo()
    try:
        return YOLO(str(path))
    except Exception as exc:
        raise ImageModelError(f"The model file could not be loaded ({type(exc).__name__}).") from exc


def predict_paths(model, paths: list[str], imgsz: int) -> list[str]:
    """Predicted class names (display form) for many image files."""
    out: list[str] = []
    for i in range(0, len(paths), 32):
        for r in model.predict(paths[i:i + 32], imgsz=imgsz, verbose=False, device="cpu"):
            out.append(_label(str(r.names[int(r.probs.top1)])))
    return out


def evaluate_model(model_path: str, imgsz: int, root: Optional[Path] = None, split: str = "test") -> dict:
    root = root or idd.IMAGE_DIR
    paths, labels = [], []
    for c in idd.class_folders():
        for p in sorted((root / split / c).glob("*.png")):
            paths.append(str(p))
            labels.append(_label(c))
    if not paths:
        raise ImageModelError(f"No {split} images found in {root}.")
    preds = predict_paths(_load_yolo(model_path), paths, imgsz)
    return model_evaluation.metrics_from_predictions(paths, labels, preds, DOC_CATEGORIES)


# ------------------------------------------------------------------ training
def train(epochs: int = 5, imgsz: int = 128, train_per_class: int = 60, rebuild_dataset: bool = False,
          save: bool = True, progress: Optional[Callable[[int, int, dict], None]] = None) -> dict:
    """Fine-tune yolo26n-cls. Returns metadata (metrics on the held-out test images, timing, history).

    progress(epoch, total_epochs, metrics) is called after every epoch.
    """
    epochs = max(1, min(int(epochs), MAX_EPOCHS))
    train_per_class = max(10, min(int(train_per_class), MAX_PER_CLASS))
    if not _TRAIN_LOCK.acquire(blocking=False):
        raise ImageModelError("Another training run is already in progress. Please wait for it to finish.")
    try:
        YOLO, _ = vision._import_yolo()
        root = ensure_dataset(train_per_class, rebuild_dataset)
        base_path, base_source = vision._resolve_weights("classifier")
        try:
            model = YOLO(base_path)
        except Exception as exc:
            raise ImageModelError(f"Could not load the pretrained base model ({type(exc).__name__}).") from exc

        history: list[dict] = []

        def on_epoch_end(trainer):
            m = {k: float(v) for k, v in dict(trainer.metrics).items()}
            row = {"epoch": min(int(trainer.epoch) + 1, epochs), "val_accuracy": m.get("metrics/accuracy_top1"),
                   "val_loss": m.get("val/loss")}
            if history and history[-1]["epoch"] == row["epoch"]:
                history[-1] = row                      # the final validation repeats the last epoch: no new progress
                return
            history.append(row)
            if progress:
                progress(row["epoch"], epochs, row)

        model.add_callback("on_fit_epoch_end", on_epoch_end)
        run_name = f"run_{uuid.uuid4().hex[:8]}"
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        try:
            model.train(data=str(root), epochs=epochs, imgsz=imgsz, batch=16, device="cpu", workers=0,
                        plots=False, verbose=False, project=str(RUNS_DIR), name=run_name, exist_ok=True,
                        amp=False, val=True, seed=0)
        except Exception as exc:
            logger.exception("Fine-tuning failed")
            raise ImageModelError(f"Training failed ({type(exc).__name__}). Details are in results/app.log.") from exc
        seconds = time.perf_counter() - started

        best = RUNS_DIR / run_name / "weights" / "best.pt"
        if not best.exists():
            raise ImageModelError("Training finished but no model file was produced.")
        metrics = evaluate_model(str(best), imgsz, root)
        params = sum(p.numel() for p in model.model.parameters())
        meta = {
            "base_model": "yolo26n-cls.pt (pretrained)", "base_source": base_source,
            "epochs": epochs, "imgsz": imgsz, "train_seconds": round(seconds, 1),
            "n_train": sum(dataset_summary(root)["counts"]["train"].values()),
            "n_test": metrics["n_samples"], "params": int(params), "history": history,
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "data": "synthetic document images (see modules/image_dataset.py)", "metrics": metrics,
            "weights": str(best),
        }
        if save:
            activate_weights(best, meta)
            meta["weights"] = str(IMAGE_MODEL_FILE)
        logger.info("Fine-tuned in %.1fs, test accuracy %.3f", seconds, metrics["accuracy"])
        return meta
    finally:
        _TRAIN_LOCK.release()


def activate_weights(weights: str | Path, meta: dict) -> None:
    """Make a trained weights file the active document-image classifier."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(weights, IMAGE_MODEL_FILE)
    saved = dict(meta)
    saved["weights"] = str(IMAGE_MODEL_FILE)
    IMAGE_META_FILE.write_text(json.dumps(saved, indent=2), encoding="utf-8")


def has_model() -> bool:
    return IMAGE_MODEL_FILE.exists() and IMAGE_META_FILE.exists()


def load_meta() -> Optional[dict]:
    try:
        return json.loads(IMAGE_META_FILE.read_text(encoding="utf-8")) if IMAGE_META_FILE.exists() else None
    except (json.JSONDecodeError, OSError):
        return None


def classify_image(img: Image.Image) -> dict:
    """Classify one page image with the active fine-tuned model."""
    meta = load_meta()
    if not has_model() or meta is None:
        raise ImageModelError("No fine-tuned image model yet. Train one on the AI Model Training page.")
    model = _load_yolo(str(IMAGE_MODEL_FILE))
    r = model.predict(img, imgsz=meta["imgsz"], verbose=False, device="cpu")[0]
    probs = r.probs.data.cpu().numpy()
    names = [_label(str(r.names[i])) for i in range(len(probs))]
    order = np.argsort(probs)[::-1]
    return {"category": names[order[0]], "confidence": round(float(probs[order[0]]), 3),
            "probabilities": {names[i]: round(float(probs[i]), 3) for i in order}}


# ------------------------------------------------------------------ experiments (AutoML page)
def run_experiments(configs: list[dict], train_per_class: int = 60,
                    progress: Optional[Callable[[str], None]] = None) -> dict:
    """Fine-tune the same pretrained model with different settings and compare them.

    configs: [{'name':..., 'epochs':..., 'imgsz':...}, ...]. Nothing is saved as the active model.
    """
    if not configs:
        raise ValueError("Choose at least one configuration.")
    notify = progress or (lambda m: None)
    rows, metas = [], {}
    ensure_dataset(train_per_class)
    for cfg in configs:
        notify(f"Fine-tuning '{cfg['name']}' ({cfg['epochs']} epochs, {cfg['imgsz']} px)...")
        meta = train(cfg["epochs"], cfg["imgsz"], train_per_class, save=False)
        m = meta["metrics"]
        rows.append({"Configuration": cfg["name"], "Epochs": cfg["epochs"], "Image size": cfg["imgsz"],
                     "Accuracy": round(m["accuracy"], 4), "Precision": round(m["precision_macro"], 4),
                     "Recall": round(m["recall_macro"], 4), "F1-score": round(m["f1_macro"], 4),
                     "Training time (s)": meta["train_seconds"]})
        metas[cfg["name"]] = meta
    best = max(rows, key=lambda r: (r["F1-score"], -r["Training time (s)"]))["Configuration"]
    return {"rows": rows, "metas": metas, "best": best}


def activate_experiment(result: dict, name: str) -> dict:
    meta = result["metas"][name]
    activate_weights(meta["weights"], meta)
    return meta
