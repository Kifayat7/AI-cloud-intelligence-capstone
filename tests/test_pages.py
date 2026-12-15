"""UI tests: every page renders, key buttons work, failures show friendly messages.

Streamlit's test runner cannot upload files, so file pages are driven through a small
harness that fakes the uploader (see tests/harness.py) while running the real page code.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
PAGES = ["🏠  Dashboard", "📄  Document Analysis", "🧠  Text Intelligence", "🖼️  Image Recognition",
         "🏋️  AI Model Training", "📈  Model Evaluation", "🧪  AutoML Experiments", "📡  Edge AI / HiLens",
         "☁️  Cloud Integration", "ℹ️  About Project"]


@pytest.fixture(autouse=True)
def clean_state():
    from cloud import base
    from config.settings import METRICS_FILE
    METRICS_FILE.unlink(missing_ok=True)
    base._VERIFIED.clear(); base._FAILED.clear()      # "verified" is remembered per process; start every test clean
    yield
    METRICS_FILE.unlink(missing_ok=True)


def open_page(name, script="app.py"):
    at = AppTest.from_file(str(ROOT / script), default_timeout=120).run()
    at.radio[0].set_value(name).run()
    return at


def button(at, text):
    return next(b for b in at.button if text in b.label)


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(page):
    at = open_page(page)
    assert not at.exception, at.exception[0].value


def test_text_page_analyses_example():
    at = open_page("🧠  Text Intelligence")
    button(at, "Payment reminder").click().run()
    button(at, "Analyze").click().run()
    metrics = dict((m.label, m.value) for m in at.metric)
    assert metrics["Category"] == "Payment Reminder" and metrics["Sentiment"].startswith("Negative")


def test_text_page_rejects_empty_input():
    at = open_page("🧠  Text Intelligence")
    button(at, "Analyze").click().run()
    assert any("enter some text" in e.value for e in at.error)


def test_training_evaluation_dashboard_flow():
    at = open_page("🏋️  AI Model Training")
    button(at, "Train Model").click().run()
    assert any("Model saved" in s.value for s in at.success)
    at = open_page("📈  Model Evaluation")
    assert dict((m.label, m.value) for m in at.metric)["Accuracy"].endswith("%")
    at = open_page("🏠  Dashboard")
    md = " ".join(m.value for m in at.markdown)
    assert "Not trained yet" not in md


def test_automl_runs():
    at = open_page("🧪  AutoML Experiments")
    button(at, "Run Experiments").click().run()
    assert any("Best by F1" in s.value for s in at.success) and len(at.dataframe[0].value) == 4


def test_cloud_page_reports_disabled(monkeypatch):
    monkeypatch.delenv("ENABLE_HUAWEI_CLOUD", raising=False)
    at = open_page("☁️  Cloud Integration")
    statuses = list(at.dataframe[0].value["Status"])
    assert statuses[0] == "Disabled (default)" and not any("Connected" in s for s in statuses)


# ---------------------------------------------------------------- file pages via the harness
def run_harness(page, file, click=""):
    os.environ["UPFILE"], os.environ["CLICK"] = str(file), click
    at = AppTest.from_file(str(ROOT / "tests" / "harness.py"), default_timeout=120).run()
    at.radio[0].set_value(page).run()
    return at


def test_document_page_real_ocr_on_sample_invoice():
    pytest.importorskip("rapidocr_onnxruntime")
    at = run_harness("📄  Document Analysis", ROOT / "assets" / "sample_invoice.png", "Process Document")
    assert not at.exception and not at.error
    df = at.dataframe[0].value
    fields = dict(zip(df["Field"], df["Value"]))
    assert fields["Invoice Number"] == "INV-1024" and fields["Total Amount"] == "$450.00"
    assert dict((m.label, m.value) for m in at.metric)["Document type"] == "Invoice"


def test_document_page_rejects_fake_png(tmp_path):
    bad = tmp_path / "evil.png"
    bad.write_bytes(b"not a png")
    at = run_harness("📄  Document Analysis", bad)
    assert any("does not look like a real PNG" in e.value for e in at.error)


def _bus_image():
    try:
        import ultralytics
        path = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
        return path if path.exists() else None
    except ImportError:
        return None


def test_vision_page_without_ultralytics_shows_friendly_error():
    try:
        import ultralytics  # noqa: F401
        pytest.skip("Ultralytics installed")
    except ImportError:
        at = run_harness("🖼️  Image Recognition", ROOT / "assets" / "sample_invoice.png", "Identify Image")
        assert not at.exception and any("not installed" in e.value for e in at.error)


def test_vision_page_classifies_with_real_yolo_model():
    img = _bus_image()
    if img is None:
        pytest.skip("Ultralytics test image not available")
    at = run_harness("🖼️  Image Recognition", img, "Identify Image")
    assert not at.exception and not at.error
    top = dict((m.label, m.value) for m in at.metric)["Top label"]
    assert any(w in top for w in ("bus", "van", "trolley", "cab")), top


def test_vision_page_detects_with_real_yolo_model():
    img = _bus_image()
    if img is None:
        pytest.skip("Ultralytics test image not available")
    os.environ["UPFILE"], os.environ["CLICK"] = str(img), "Detect Objects"
    at = AppTest.from_file(str(ROOT / "tests" / "harness.py"), default_timeout=180).run()
    at.radio[0].set_value("🖼️  Image Recognition").run()
    next(r for r in at.radio if r.label == "What do you want to do?").set_value("📦 Detect objects (boxes)").run()
    assert not at.exception and not at.error
    assert any("person" in s.value and "bus" in s.value for s in at.success)


# ---------------------------------------------------------------- image fine-tuning, export and cloud panels
def _need_yolo_cls():
    pytest.importorskip("ultralytics")
    from config.settings import PRETRAINED_DIR, PRETRAINED_MODELS
    if not (PRETRAINED_DIR / PRETRAINED_MODELS["classifier"]["file"]).exists():
        pytest.skip("yolo26n-cls.pt is not in models/pretrained/")


def _slider(at, label):
    return next(w for w in at.slider if w.label == label)


@pytest.fixture()
def no_saved_image_model():
    from modules import image_classifier as ic
    existed = ic.IMAGE_MODEL_FILE.exists()
    yield
    if not existed:
        ic.IMAGE_MODEL_FILE.unlink(missing_ok=True)
        ic.IMAGE_META_FILE.unlink(missing_ok=True)


def test_training_page_fine_tunes_then_evaluation_and_automl_use_it(no_saved_image_model):
    _need_yolo_cls()
    at = open_page("🏋️  AI Model Training")
    _slider(at, "Epochs").set_value(1)
    _slider(at, "Training images per class").set_value(20)
    at.select_slider[0].set_value(64)
    next(c for c in at.checkbox if c.label == "Generate a fresh dataset").set_value(True)
    button(at, "Fine-tune the Model").click().run()
    assert not at.exception and not at.error
    assert any("Fine-tuned in" in s.value for s in at.success)

    at = open_page("📈  Model Evaluation")
    labels = [m.label for m in at.metric]
    assert "F1-score (macro)" in labels and not at.exception

    at = open_page("🧪  AutoML Experiments")
    next(m for m in at.multiselect if m.label == "Settings to compare").set_value(["Quick (2 epochs, 64 px)"])
    _slider(at, "Training images per class").set_value(20)
    button(at, "Run Image Experiments").click().run()
    assert not at.exception and not at.error
    assert any("Best by F1-score" in s.value for s in at.success)


def test_evaluation_page_offers_training_when_no_image_model(no_saved_image_model):
    from modules import image_classifier as ic
    if ic.has_model():
        pytest.skip("a saved image model exists")
    at = open_page("📈  Model Evaluation")
    assert not at.exception and any("No fine-tuned image model" in i.value for i in at.info)


def test_edge_page_exports_onnx_and_compares_with_pytorch():
    _need_yolo_cls()
    pytest.importorskip("onnx")
    img = _bus_image()
    if img is None:
        pytest.skip("test image unavailable")
    at = run_harness("📡  Edge AI / HiLens", img, "Export to ONNX")
    assert not at.exception and not at.error
    assert any("Exported" in s.value for s in at.success)


def test_cloud_page_shows_test_buttons_but_never_claims_connected(monkeypatch):
    monkeypatch.setenv("ENABLE_HUAWEI_CLOUD", "true")
    for k, v in (("HUAWEI_AK", "ak"), ("HUAWEI_SK", "sk"), ("HUAWEI_REGION", "cn-north-4"), ("HUAWEI_PROJECT_ID", "p")):
        monkeypatch.setenv(k, v)
    pytest.importorskip("obs")
    at = open_page("☁️  Cloud Integration")
    assert not at.exception
    statuses = dict(zip(at.dataframe[0].value["Service"], at.dataframe[0].value["Status"]))
    assert statuses["OBS"] == "Configured, not verified" and not any("Connected" in s for s in statuses.values())
    assert any("Test OBS" in b.label for b in at.button)
    shown = " ".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info])
    assert '"sk"' not in shown and "ak" not in shown.split()    # the configured key values are never displayed


def test_cloud_page_without_config_has_no_test_buttons(monkeypatch):
    monkeypatch.delenv("ENABLE_HUAWEI_CLOUD", raising=False)
    at = open_page("☁️  Cloud Integration")
    assert not at.exception and not any("Test " in b.label for b in at.button)
    assert any("No service is ready to test" in i.value for i in at.info)
