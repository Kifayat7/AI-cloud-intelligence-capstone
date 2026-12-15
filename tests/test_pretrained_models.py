"""Tests that run the REAL pretrained models. Skipped automatically if a package or file is missing."""
import hashlib
import time
from pathlib import Path

import pytest

from config.settings import PRETRAINED_DIR, PRETRAINED_MODELS
from modules import ocr, vision

ROOT = Path(__file__).resolve().parent.parent
ultralytics = pytest.importorskip("ultralytics")
BUS = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"


def need(key):
    if not (PRETRAINED_DIR / PRETRAINED_MODELS[key]["file"]).exists():
        pytest.skip(f"{PRETRAINED_MODELS[key]['file']} is not in models/pretrained/")


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("key", ["ocr_detector", "ocr_recognizer", "classifier", "detector"])
def test_model_files_match_expected_checksums(key):
    need(key)
    assert md5(PRETRAINED_DIR / PRETRAINED_MODELS[key]["file"]) == PRETRAINED_MODELS[key]["md5"]


def test_classifier_names_a_bus():
    need("classifier")
    img = vision.open_image(BUS.read_bytes())
    model = vision.load_classifier()
    assert model.source.startswith("local file") and len(model.categories) == 1000
    res = vision.predict(img, model, top_k=3)
    assert any(w in res["predictions"][0]["label"] for w in ("bus", "van", "trolley"))
    assert abs(sum(p["confidence"] for p in vision.predict(img, model, top_k=1000)["predictions"]) - 1) < 0.01


def test_detector_finds_bus_and_people_and_threshold_works():
    need("detector")
    img = vision.open_image(BUS.read_bytes())
    model = vision.load_detector()
    res = vision.run_detection(img, model, conf=0.25)
    assert res["counts"].get("bus") == 1 and res["counts"].get("person", 0) >= 3
    assert all(0 <= d["confidence"] <= 1 and d["box"][2] > d["box"][0] for d in res["detections"])
    strict = vision.run_detection(img, model, conf=0.95)
    assert len(strict["detections"]) < len(res["detections"])


def test_edge_benchmarks_run_on_real_models():
    need("classifier"); need("detector")
    from edge import hilens_demo
    img = vision.open_image(BUS.read_bytes())
    cls = hilens_demo.benchmark_resolutions(vision.load_classifier(), img, runs=1)
    assert len(cls["rows"]) == 3 and cls["params_millions"] > 1
    det = hilens_demo.benchmark_detector(vision.load_detector(), img, runs=1)
    assert [r["Input size"] for r in det["rows"]] == ["640x640", "480x480", "320x320"]


def test_easyocr_with_the_provided_craft_model_reads_the_sample_invoice():
    pytest.importorskip("easyocr")
    need("ocr_detector"); need("ocr_recognizer")
    res = ocr.process_document((ROOT / "assets" / "sample_invoice.png").read_bytes(), ".png", engine="easyocr")
    assert "CRAFT" in res.engine
    f = res.fields
    assert f["Invoice Number"] == "INV-1024" and f["Total Amount"] == "$450.00"
    assert f["Customer Name"] == "ABC Company" and f["Date"] == "05-12-2026"
    assert sum(v is not None for v in f.values()) >= 5
