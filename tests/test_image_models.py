"""Fine-tuning of the pretrained YOLO classifier and ONNX export (real models; skipped if unavailable)."""
import hashlib
from pathlib import Path

import pytest
from PIL import Image

pytest.importorskip("ultralytics")
from config.settings import PRETRAINED_DIR, PRETRAINED_MODELS  # noqa: E402
from modules import image_classifier as ic, image_dataset as idd, vision  # noqa: E402

if not (PRETRAINED_DIR / PRETRAINED_MODELS["classifier"]["file"]).exists():
    pytest.skip("yolo26n-cls.pt is not in models/pretrained/", allow_module_level=True)


@pytest.fixture(autouse=True)
def keep_user_model_untouched():
    """Tests that save a model must not leave one behind."""
    before = (ic.IMAGE_MODEL_FILE.exists(), ic.IMAGE_META_FILE.exists())
    yield
    if not before[0]:
        ic.IMAGE_MODEL_FILE.unlink(missing_ok=True)
    if not before[1]:
        ic.IMAGE_META_FILE.unlink(missing_ok=True)


def test_dataset_has_no_shared_images_and_four_classes(tmp_path):
    root = idd.build(tmp_path / "ds", train_per_class=6, val_per_class=3, test_per_class=3)
    sums = {s: {hashlib.md5(p.read_bytes()).hexdigest() for p in (root / s).rglob("*.png")} for s in ("train", "val", "test")}
    assert not (sums["train"] & sums["test"]) and not (sums["train"] & sums["val"])
    assert {p.name for p in (root / "train").iterdir()} == set(idd.class_folders())
    assert len(sums["train"]) == 24


def test_fine_tuning_runs_reports_progress_and_scores(tmp_path):
    seen = []
    meta = ic.train(epochs=2, imgsz=64, train_per_class=12, rebuild_dataset=True, save=False,
                    progress=lambda e, n, r: seen.append((e, n)))
    assert seen == [(1, 2), (2, 2)]                      # the final validation is not counted as an extra epoch
    m = meta["metrics"]
    assert 0 <= m["accuracy"] <= 1 and len(m["confusion_matrix"]) == 4 and m["n_samples"] == 80
    assert meta["params"] > 1_000_000 and meta["base_model"].startswith("yolo26n-cls")
    assert Path(meta["weights"]).exists() and len(meta["history"]) == 2


def test_save_activates_model_and_classifies_a_receipt():
    meta = ic.train(epochs=3, imgsz=96, train_per_class=30, rebuild_dataset=True, save=True)
    assert ic.has_model() and ic.load_meta()["epochs"] == 3
    path = sorted((idd.IMAGE_DIR / "test" / "Receipt").glob("*.png"))[0]
    res = ic.classify_image(Image.open(path))
    assert set(res["probabilities"]) == {"Invoice", "Receipt", "Resume", "Application Form"}
    assert abs(sum(res["probabilities"].values()) - 1) < 0.02
    assert meta["metrics"]["accuracy"] > 0.6                 # far above the 25% chance level


def test_evaluate_matches_training_report():
    meta = ic.train(epochs=2, imgsz=64, train_per_class=12, rebuild_dataset=True, save=True)
    again = ic.evaluate_model(str(ic.IMAGE_MODEL_FILE), 64)
    assert again["accuracy"] == pytest.approx(meta["metrics"]["accuracy"])


def test_second_training_at_the_same_time_is_refused():
    assert ic._TRAIN_LOCK.acquire(blocking=False)
    try:
        with pytest.raises(ic.ImageModelError, match="already in progress"):
            ic.train(epochs=1, imgsz=64, train_per_class=10, save=False)
    finally:
        ic._TRAIN_LOCK.release()


def test_limits_are_enforced():
    meta = ic.train(epochs=999, imgsz=64, train_per_class=10, rebuild_dataset=True, save=False)
    assert meta["epochs"] == ic.MAX_EPOCHS


def test_classify_without_a_model_gives_friendly_error():
    ic.IMAGE_MODEL_FILE.unlink(missing_ok=True); ic.IMAGE_META_FILE.unlink(missing_ok=True)
    with pytest.raises(ic.ImageModelError, match="No fine-tuned"):
        ic.classify_image(Image.new("RGB", (50, 50)))


def test_experiments_compare_settings_without_activating():
    res = ic.run_experiments([{"name": "tiny", "epochs": 1, "imgsz": 64}, {"name": "tiny2", "epochs": 2, "imgsz": 64}],
                             train_per_class=10)
    assert [r["Configuration"] for r in res["rows"]] == ["tiny", "tiny2"] and res["best"] in ("tiny", "tiny2")
    assert not ic.has_model()
    ic.activate_experiment(res, res["best"])
    assert ic.has_model()


def test_onnx_export_matches_pytorch_result():
    pytest.importorskip("onnx")
    bus = Path(__import__("ultralytics").__file__).parent / "assets" / "bus.jpg"
    from edge import export as ex
    img = vision.open_image(bus.read_bytes())
    e = ex.export_onnx("Pretrained classifier (yolo26n-cls)", 160)
    assert Path(e["onnx_path"]).exists() and e["size_mb"] > 1
    cmp = ex.compare_runtimes(e, img, runs=3)
    assert cmp["same_result"] and len(cmp["rows"]) == 2 and cmp["speedup"] > 0


def test_export_unknown_model_is_a_friendly_error():
    from edge import export as ex
    with pytest.raises(ex.EdgeExportError):
        ex.export_onnx("nope")
