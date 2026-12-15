"""Computer vision with two pretrained Ultralytics YOLO26 models (run locally on CPU):

  * yolo26n-cls.pt : image CLASSIFICATION (ImageNet, 1,000 classes)
  * yolo26n.pt     : OBJECT DETECTION with boxes (COCO, 80 classes)

The weight files live in models/pretrained/. If a file is missing, Ultralytics downloads the
official file with the same name. PyTorch/Ultralytics are imported lazily, so the rest of the
app works even if they are not installed.

LICENSE NOTE: Ultralytics YOLO is released under AGPL-3.0. Read the licence before you publish
or deploy this project; see README.
"""
from __future__ import annotations

import csv
import io
import os
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from config.settings import MAX_IMAGE_PIXELS, PRETRAINED_DIR, PRETRAINED_MODELS
from utils.helpers import get_logger
from utils.memory import load_exclusive

# Safer defaults for a web server: no runtime pip installs, quiet logs.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_VERBOSE", "false")

logger = get_logger("vision")

CLASSIFIER_NAME = "YOLO26n-cls (ImageNet, 1,000 classes)"
DETECTOR_NAME = "YOLO26n (COCO, 80 classes)"
DEFAULT_MODEL = CLASSIFIER_NAME   # name of the model used by the Edge demo


class VisionError(Exception):
    """A problem the user can understand."""


class VisionDependencyError(VisionError):
    """Ultralytics / PyTorch is not installed."""


@dataclass
class VisionModel:
    """A loaded classifier."""
    name: str
    categories: list[str]
    infer: Callable[[Image.Image, Optional[int]], np.ndarray]   # image (+ optional size) -> probabilities
    params: int
    size_mb: float                                               # size of the weight file
    set_threads: Callable[[Optional[int]], int]                  # returns the previous thread count
    source: str = "local file"


@dataclass
class DetectorModel:
    """A loaded object detector."""
    name: str
    categories: list[str]
    detect: Callable[[Image.Image, float, int], list[dict]]     # image, confidence, size -> detections
    params: int
    size_mb: float
    set_threads: Callable[[Optional[int]], int]
    source: str = "local file"


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def _import_yolo():
    try:
        import torch
        from ultralytics import YOLO, settings
    except ImportError as exc:
        raise VisionDependencyError(
            "Ultralytics and PyTorch are not installed, so image recognition is unavailable. "
            "Run: pip install ultralytics"
        ) from exc
    try:
        settings.update({"sync": False})  # no usage analytics
    except Exception:
        pass
    return YOLO, torch


def _resolve_weights(key: str) -> tuple[str, str]:
    """Return (path or official name, source description)."""
    info = PRETRAINED_MODELS[key]
    local = PRETRAINED_DIR / info["file"]
    if local.exists():
        return str(local), "local file in models/pretrained/"
    return info["file"], "official weights downloaded by Ultralytics (file not found locally)"


def _load_yolo(key: str, expected_task: str):
    YOLO, torch = _import_yolo()
    path, source = _resolve_weights(key)
    try:
        model = YOLO(path)
    except Exception as exc:
        logger.exception("YOLO model failed to load")
        raise VisionError(
            f"Could not load {PRETRAINED_MODELS[key]['file']}. Put the file in models/pretrained/ "
            f"(or check your internet connection so it can be downloaded). ({type(exc).__name__})"
        ) from exc
    if model.task != expected_task:
        raise VisionError(f"{PRETRAINED_MODELS[key]['file']} is a '{model.task}' model, expected '{expected_task}'.")
    params = sum(p.numel() for p in model.model.parameters())
    try:
        size_mb = round(os.path.getsize(path) / 1e6, 1)
    except OSError:
        size_mb = round(params * 4 / 1e6, 1)

    def set_threads(n: Optional[int]) -> int:
        previous = torch.get_num_threads()
        if n:
            torch.set_num_threads(n)
        return previous

    return model, params, size_mb, set_threads, source


def _build_classifier() -> VisionModel:
    model, params, size_mb, set_threads, source = _load_yolo("classifier", "classify")
    names = [str(model.names[i]).replace("_", " ") for i in range(len(model.names))]

    def infer(img: Image.Image, size: Optional[int] = None) -> np.ndarray:
        result = model.predict(img, imgsz=size or 224, verbose=False, device="cpu")[0]
        return result.probs.data.cpu().numpy()

    logger.info("Loaded classifier (%s)", source)
    return VisionModel(CLASSIFIER_NAME, names, infer, params, size_mb, set_threads, source)


def _build_detector() -> DetectorModel:
    model, params, size_mb, set_threads, source = _load_yolo("detector", "detect")
    names = [str(model.names[i]) for i in range(len(model.names))]

    def detect(img: Image.Image, conf: float = 0.25, size: int = 640) -> list[dict]:
        result = model.predict(img, imgsz=size, conf=conf, verbose=False, device="cpu")[0]
        out = []
        for box in result.boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            out.append({"label": names[int(box.cls)], "confidence": round(float(box.conf), 4),
                        "box": [round(x1), round(y1), round(x2), round(y2)]})
        return sorted(out, key=lambda d: -d["confidence"])

    logger.info("Loaded detector (%s)", source)
    return DetectorModel(DETECTOR_NAME, names, detect, params, size_mb, set_threads, source)


def load_model(display_name: str = CLASSIFIER_NAME) -> VisionModel:
    """Load the classifier (kept for the Edge demo and older callers)."""
    return load_exclusive("yolo-classifier", _build_classifier)


def load_classifier() -> VisionModel:
    return load_exclusive("yolo-classifier", _build_classifier)


def load_detector() -> DetectorModel:
    return load_exclusive("yolo-detector", _build_detector)


def model_inventory() -> list[dict]:
    """Which pretrained files are present (no model is loaded)."""
    rows = []
    for info in PRETRAINED_MODELS.values():
        path = PRETRAINED_DIR / info["file"]
        rows.append({
            "File": info["file"], "Role": info["role"], "Used by": info["used_by"],
            "Present": "Yes" if path.exists() else "No (will be downloaded if possible)",
            "Size (MB)": round(path.stat().st_size / 1e6, 1) if path.exists() else None,
            "License": info["license"],
        })
    return rows


# ----------------------------------------------------------------------------
# Images and results
# ----------------------------------------------------------------------------
def open_image(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > MAX_IMAGE_PIXELS:
            raise VisionError("The image is too large (more than 50 megapixels).")
        img.load()
        return ImageOps.exif_transpose(img).convert("RGB")
    except VisionError:
        raise
    except Exception as exc:
        raise VisionError("The image could not be read. It may be corrupted.") from exc


def top_predictions(probs: np.ndarray, categories: list[str], top_k: int = 5) -> list[dict]:
    order = np.argsort(probs)[::-1][:top_k]
    return [{"rank": i + 1, "label": categories[j], "confidence": round(float(probs[j]), 4)}
            for i, j in enumerate(order)]


def predict(img: Image.Image, model: VisionModel, top_k: int = 5, size: Optional[int] = None) -> dict:
    started = time.perf_counter()
    probs = model.infer(img, size)
    ms = (time.perf_counter() - started) * 1000
    return {"mode": "classify", "model": model.name, "predictions": top_predictions(probs, model.categories, top_k),
            "latency_ms": round(ms, 1)}


def run_detection(img: Image.Image, model: DetectorModel, conf: float = 0.25, size: int = 640) -> dict:
    started = time.perf_counter()
    dets = model.detect(img, conf, size)
    ms = (time.perf_counter() - started) * 1000
    counts: dict[str, int] = {}
    for d in dets:
        counts[d["label"]] = counts.get(d["label"], 0) + 1
    return {"mode": "detect", "model": model.name, "detections": dets, "counts": counts,
            "confidence_threshold": conf, "image_size": size, "latency_ms": round(ms, 1)}


_PALETTE = ["#2563EB", "#7C3AED", "#10B981", "#F59E0B", "#EF4444", "#06B6D4", "#EC4899", "#84CC16"]


def draw_boxes(img: Image.Image, detections: list[dict]) -> Image.Image:
    """Return a copy of the image with labelled boxes."""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    width = max(2, round(min(out.size) / 200))
    font = ImageFont.load_default()
    colors: dict[str, str] = {}
    for d in detections:
        color = colors.setdefault(d["label"], _PALETTE[len(colors) % len(_PALETTE)])
        x1, y1, x2, y2 = d["box"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        text = f"{d['label']} {d['confidence'] * 100:.0f}%"
        left, top, right, bottom = draw.textbbox((x1, y1), text, font=font)
        draw.rectangle([left - 2, top - 2, right + 2, bottom + 2], fill=color)
        draw.text((x1, y1), text, fill="white", font=font)
    return out


# Simple, transparent grouping of ImageNet labels into broad categories (rule-based, not a model).
_GROUPS = {
    "Electronics": ["laptop", "notebook", "computer", "monitor", "screen", "keyboard", "mouse", "desktop",
                    "television", "cellular", "phone", "ipod", "remote control", "printer", "modem", "radio",
                    "projector", "joystick", "hard disc", "web site"],
    "Animal": ["dog", "cat", "retriever", "terrier", "poodle", "bird", "fish", "lion", "tiger", "bear",
               "horse", "cow", "sheep", "elephant", "monkey", "snake", "spider", "tabby", "hound", "shepherd"],
    "Vehicle": ["car", "truck", "bus", "bike", "bicycle", "motor", "cab", "van", "jeep", "limousine",
                "airplane", "ship", "boat", "train", "scooter", "minibus", "ambulance"],
    "Food": ["pizza", "burger", "hotdog", "banana", "orange", "lemon", "apple", "strawberry", "ice cream",
             "coffee", "espresso", "bagel", "pretzel", "mushroom", "broccoli", "cheeseburger", "plate"],
    "Furniture": ["chair", "table", "desk", "sofa", "couch", "bed", "bookcase", "wardrobe", "studio couch"],
}


def broad_category(label: str) -> Optional[str]:
    low = label.lower()
    for group, words in _GROUPS.items():
        if any(w in low for w in words):
            return group
    return None


def _safe_cell(value) -> str:
    value = str(value)
    return "'" + value if value[:1] in ("=", "@") or (value[:1] in ("+", "-") and not value[1:2].isdigit()) else value


def results_to_csv(result: dict, filename: str) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    if result.get("mode") == "detect":
        writer.writerow(["Label", "Confidence", "x1", "y1", "x2", "y2"])
        for d in result["detections"]:
            writer.writerow([d["label"], f"{d['confidence']:.4f}", *d["box"]])
    else:
        writer.writerow(["Rank", "Label", "Confidence", "Broad category (rule-based)"])
        for p in result["predictions"]:
            writer.writerow([p["rank"], p["label"], f"{p['confidence']:.4f}", broad_category(p["label"]) or ""])
    writer.writerow([])
    writer.writerow(["Model", result["model"]])
    writer.writerow(["Latency (ms)", result["latency_ms"]])
    writer.writerow(["Source file", _safe_cell(filename)])
    return buf.getvalue().encode("utf-8-sig")
