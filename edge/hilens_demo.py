"""Edge AI content and a LOCAL edge-style inference demo.

IMPORTANT: this is a local simulation of edge constraints (one CPU thread, smaller input
sizes). It does NOT use a Huawei HiLens device or the HiLens service.
"""
from __future__ import annotations

import time
from typing import Optional

from PIL import Image

from modules import vision

# ---------------------------------------------------------------- diagrams (Graphviz DOT)
EDGE_WORKFLOW_DOT = """
digraph G {
  rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];
  cam   [label="Camera / sensor", fillcolor="#E0F2FE"];
  pre   [label="Pre-process\\n(resize, normalise)", fillcolor="#E0F2FE"];
  model [label="Optimised model\\non the edge device", fillcolor="#DDD6FE"];
  act   [label="Local decision\\n(alert, count, label)", fillcolor="#D1FAE5"];
  cloud [label="Cloud\\n(management, storage,\\nre-training)", fillcolor="#FEF3C7"];
  cam -> pre -> model -> act;
  act -> cloud [label=" results only", style=dashed, fontsize=10];
  cloud -> model [label=" new model version", style=dashed, fontsize=10];
}
"""

HILENS_ARCH_DOT = """
digraph G {
  rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];
  data  [label="Training data\\n(OBS)", fillcolor="#FEF3C7"];
  ma    [label="ModelArts\\n(train / evaluate)", fillcolor="#DDD6FE"];
  hl    [label="HiLens console\\n(models, skills, devices)", fillcolor="#DBEAFE"];
  dev   [label="Edge device\\n(e.g. HiLens Kit)", fillcolor="#D1FAE5"];
  cam   [label="Camera", fillcolor="#E0F2FE"];
  data -> ma -> hl -> dev; cam -> dev;
  dev -> hl [label=" status / results", style=dashed, fontsize=10];
}
"""

COMPARISON = [
    ("Where inference runs", "Remote data centre", "On or next to the device"),
    ("Latency", "Network round trip added", "No network hop, typically lower"),
    ("Works offline", "No", "Yes (after deployment)"),
    ("Bandwidth", "Sends raw images/video", "Sends only results"),
    ("Privacy", "Data leaves the site", "Data can stay on site"),
    ("Compute power", "Large and scalable", "Limited by the device"),
    ("Model size", "Can be very large", "Must be small or optimised"),
    ("Updating models", "Instant, central", "Must be rolled out to devices"),
    ("Cost pattern", "Pay per use or per server", "Device purchase + management"),
]

HILENS_FACTS = [
    "Huawei HiLens is described in Huawei's documentation as a device-cloud AI application development "
    "and management platform.",
    "A HiLens *skill* is an AI application made of a model plus logic code. Skills are installed on devices "
    "from the HiLens console.",
    "HiLens works with models trained in Huawei Cloud ModelArts, and with devices such as the HiLens Kit.",
    "Device registration and skill management happen in the cloud console, while inference runs on the device.",
]


# ---------------------------------------------------------------- local demo
def benchmark_resolutions(model: vision.VisionModel, image: Image.Image,
                          sizes=(224, 160, 112), runs: int = 5, single_thread: bool = True) -> dict:
    """Time the same image at several input sizes. Returns rows + model information."""
    previous: Optional[int] = None
    if single_thread:
        previous = model.set_threads(1)  # mimic a weak edge CPU
    try:
        model.infer(image, sizes[0])  # warm-up run (first call is always slower)
        rows = []
        for size in sizes:
            times, probs = [], None
            for _ in range(runs):
                t0 = time.perf_counter()
                probs = model.infer(image, size)
                times.append((time.perf_counter() - t0) * 1000)
            top = vision.top_predictions(probs, model.categories, 1)[0]
            rows.append({
                "Input size": f"{size}x{size}",
                "Avg latency (ms)": round(sum(times) / len(times), 1),
                "Top-1 label": top["label"],
                "Confidence": round(top["confidence"], 3),
            })
    finally:
        if previous is not None:
            model.set_threads(previous)
    return {"rows": rows, "model": model.name, "params_millions": round(model.params / 1e6, 2),
            "size_mb_fp32": model.size_mb, "threads": 1 if single_thread else "default", "runs": runs}


def benchmark_detector(model: vision.DetectorModel, image: Image.Image, sizes=(640, 480, 320),
                       conf: float = 0.25, runs: int = 3, single_thread: bool = True) -> dict:
    """Time the object detector at several input sizes (smaller = faster but may miss small objects)."""
    previous: Optional[int] = None
    if single_thread:
        previous = model.set_threads(1)
    try:
        model.detect(image, conf, sizes[0])  # warm-up
        rows = []
        for size in sizes:
            times, dets = [], []
            for _ in range(runs):
                t0 = time.perf_counter()
                dets = model.detect(image, conf, size)
                times.append((time.perf_counter() - t0) * 1000)
            rows.append({"Input size": f"{size}x{size}", "Avg latency (ms)": round(sum(times) / len(times), 1),
                         "Objects found": len(dets),
                         "Top object": f"{dets[0]['label']} ({dets[0]['confidence']:.2f})" if dets else "none"})
    finally:
        if previous is not None:
            model.set_threads(previous)
    return {"rows": rows, "model": model.name, "params_millions": round(model.params / 1e6, 2),
            "size_mb_fp32": model.size_mb, "threads": 1 if single_thread else "default", "runs": runs}
