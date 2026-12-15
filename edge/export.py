"""Export a model to ONNX (a portable format that many edge runtimes can load) and benchmark it.

This does NOT deploy to a Huawei HiLens device. Putting a model on HiLens uses Huawei's own tools and
console. Here we do the part that can be done locally: produce a runtime-independent model
file and measure whether it runs faster than the original PyTorch file (it is often larger on disk).
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Optional

from PIL import Image

from config.settings import RESULTS_DIR
from modules import image_classifier as ic
from modules import vision

EXPORT_DIR = RESULTS_DIR / "exports"

SOURCES = {
    "Pretrained classifier (yolo26n-cls)": {"key": "classifier", "task": "classify", "imgsz": 224},
    "Pretrained detector (yolo26n)": {"key": "detector", "task": "detect", "imgsz": 640},
    "Your fine-tuned document classifier": {"key": "finetuned", "task": "classify", "imgsz": None},
}


class EdgeExportError(Exception):
    """A problem the user can understand."""


def available_sources() -> dict:
    out = {}
    for name, cfg in SOURCES.items():
        if cfg["key"] == "finetuned" and not ic.has_model():
            continue
        out[name] = cfg
    return out


def _weights_for(cfg: dict) -> tuple[str, int]:
    if cfg["key"] == "finetuned":
        meta = ic.load_meta()
        return str(ic.IMAGE_MODEL_FILE), int(meta["imgsz"])
    path, _ = vision._resolve_weights(cfg["key"])
    return path, int(cfg["imgsz"])


def _check_packages() -> None:
    import importlib.util
    missing = [m for m in ("onnx", "onnxruntime") if importlib.util.find_spec(m) is None]
    if missing:
        raise EdgeExportError(f"ONNX export needs extra packages. Run: pip install {' '.join(missing)} onnxslim")


def export_onnx(source_name: str, imgsz: Optional[int] = None) -> dict:
    """Export one model to ONNX. Returns {'onnx_path','size_mb','pt_size_mb','seconds','imgsz','task'}."""
    cfg = SOURCES.get(source_name)
    if cfg is None:
        raise EdgeExportError("Unknown model.")
    _check_packages()
    YOLO, _ = vision._import_yolo()
    weights, default_size = _weights_for(cfg)
    size = int(imgsz or default_size)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    stem = {"classifier": "yolo26n-cls", "detector": "yolo26n", "finetuned": "doc_image_classifier"}[cfg["key"]]
    work = EXPORT_DIR / f"{stem}_{size}"
    work.mkdir(parents=True, exist_ok=True)
    local_pt = work / f"{stem}.pt"
    try:
        if Path(weights).exists():
            shutil.copyfile(weights, local_pt)       # export next to a copy, never inside models/pretrained
        else:
            YOLO(weights)                             # official name: let Ultralytics download it first
            raise EdgeExportError("The weight file is not in models/pretrained/. Add it and try again.")
        started = time.perf_counter()
        out = YOLO(str(local_pt)).export(format="onnx", imgsz=size, simplify=True, verbose=False)
        seconds = time.perf_counter() - started
    except EdgeExportError:
        raise
    except Exception as exc:
        raise EdgeExportError(f"Export failed ({type(exc).__name__}): {exc}") from exc
    return {"onnx_path": str(out), "pt_path": str(local_pt), "size_mb": round(os.path.getsize(out) / 1e6, 1),
            "pt_size_mb": round(os.path.getsize(local_pt) / 1e6, 1), "seconds": round(seconds, 1),
            "imgsz": size, "task": cfg["task"], "source": source_name}


def _timed(fn, runs: int) -> float:
    fn()  # warm-up
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return sum(times) / len(times)


def compare_runtimes(export: dict, image: Image.Image, runs: int = 10) -> dict:
    """Run the same image through the PyTorch file and the ONNX file and compare."""
    YOLO, _ = vision._import_yolo()
    task, size = export["task"], export["imgsz"]
    torch_model = YOLO(export["pt_path"])
    onnx_model = YOLO(export["onnx_path"], task=task)

    def summary(res) -> str:
        r = res[0]
        if task == "classify":
            return f"{str(r.names[int(r.probs.top1)]).replace('_', ' ')} ({float(r.probs.top1conf):.2f})"
        return f"{len(r.boxes)} objects"

    t_res = torch_model.predict(image, imgsz=size, verbose=False, device="cpu")
    o_res = onnx_model.predict(image, imgsz=size, verbose=False)
    t_ms = _timed(lambda: torch_model.predict(image, imgsz=size, verbose=False, device="cpu"), runs)
    o_ms = _timed(lambda: onnx_model.predict(image, imgsz=size, verbose=False), runs)
    rows = [
        {"Runtime": "PyTorch (.pt)", "File size (MB)": export["pt_size_mb"], "Avg latency (ms)": round(t_ms, 1),
         "Result": summary(t_res)},
        {"Runtime": "ONNX Runtime (.onnx)", "File size (MB)": export["size_mb"], "Avg latency (ms)": round(o_ms, 1),
         "Result": summary(o_res)},
    ]
    return {"rows": rows, "speedup": round(t_ms / o_ms, 2) if o_ms else None,
            "same_result": rows[0]["Result"] == rows[1]["Result"], "runs": runs}
