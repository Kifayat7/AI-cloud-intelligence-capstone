"""Tests for NLP, vision (post-processing), classifier, evaluation, AutoML, edge demo and cloud adapters."""
import numpy as np
import pytest
from PIL import Image

from cloud import base
from cloud.hilens import HiLensAdapter
from cloud.huawei_nlp import HuaweiNLPAdapter
from cloud.modelarts import ModelArtsAdapter
from cloud.obs import OBSAdapter
from edge import hilens_demo
from modules import automl, document_classifier as dc, model_evaluation, nlp, vision
from config.settings import DOC_CATEGORIES
from utils.validators import validate_text

PAYMENT = "Your payment is overdue. Please complete your payment immediately."


# ------------------------------------------------------------------ NLP
def test_payment_example_is_classified_by_the_model_not_hardcoded():
    res = nlp.classify_text(PAYMENT)
    assert res["category"] == "Payment Reminder" and res["confidence"] > 0.5
    assert nlp.classify_text("Can we schedule a meeting on Tuesday?")["category"] == "Meeting / Scheduling"
    assert nlp.classify_text("I am furious, the product arrived broken")["category"] == "Complaint"


def test_keywords_contain_payment_and_overdue():
    words = [k["keyword"] for k in nlp.extract_keywords(PAYMENT)]
    assert "payment" in words and "overdue" in words and "please" not in words
    assert words[0] == "payment"                      # appears twice


def test_keywords_empty_for_stopwords_only():
    assert nlp.extract_keywords("the and of to it") == []


def test_sentiment_default_engine_is_lightweight_and_gets_flagship_example_right():
    res = nlp.analyze_sentiment(PAYMENT, use_transformers=False)
    assert res["label"] == "Negative" and "VADER" in res["engine"]
    assert nlp.analyze_sentiment("Thank you, excellent service!", use_transformers=False)["label"] == "Positive"
    assert nlp.USE_TRANSFORMERS is False      # the Hugging Face model is an opt-in extra


def test_sentiment_uses_transformer_when_available(monkeypatch):
    monkeypatch.setattr(nlp, "load_exclusive", lambda name, loader: (lambda text, **k: [{"label": "NEGATIVE", "score": 0.99}]))
    res = nlp.analyze_sentiment(PAYMENT, use_transformers=True)
    assert res["label"] == "Negative" and "Hugging Face" in res["engine"]


def test_sentiment_falls_back_if_model_fails(monkeypatch):
    def boom(name, loader): raise OSError("no internet")
    monkeypatch.setattr(nlp, "load_exclusive", boom)
    res = nlp.analyze_sentiment(PAYMENT, use_transformers=True)
    assert "VADER" in res["engine"] and res["note"]


def test_language_detection():
    assert nlp.detect_language("This is a simple English sentence about payments.")["code"] == "en"
    assert nlp.detect_language("Ceci est une phrase en français pour tester la détection.")["code"] == "fr"
    assert nlp.detect_language("12345 !!!")["language"] == "Unknown"


def test_summary_shortens_long_text_and_keeps_short_text():
    long = " ".join(f"Sentence number {i} talks about invoices and payments." for i in range(10))
    s = nlp.summarize(long, 2)
    assert s["sentences_out"] == 2 and len(s["summary"]) < len(long)
    assert nlp.summarize("One short sentence.", 3)["summary"] == "One short sentence."


def test_analyze_text_one_failure_does_not_block_others(monkeypatch):
    monkeypatch.setattr(nlp, "detect_language", lambda t: (_ for _ in ()).throw(RuntimeError("x")))
    res = nlp.analyze_text(PAYMENT)
    assert res["errors"] == {"language": "RuntimeError"} and res["category"] and res["keywords"]


def test_text_validation():
    assert not validate_text("").ok and not validate_text("   ").ok and not validate_text("a" * 30000).ok
    assert validate_text("hello there").ok


def test_csv_rows():
    rows = dict(nlp.flatten_for_csv(nlp.analyze_text(PAYMENT)))
    assert rows["Category"] == "Payment Reminder" and "Keywords" in rows


# ------------------------------------------------------------------ classifier / evaluation / automl
@pytest.fixture(scope="module")
def trained():
    return dc.train_model("Logistic Regression", save=False)


def test_preprocess():
    assert dc.preprocess_text("Total: $1,234.50 to a@b.com!") == "total numtoken to emailtoken"


def test_dataset_split_has_no_leakage_and_four_classes():
    train, test = dc.load_data()
    assert set(train.label) == set(test.label) == set(DOC_CATEGORIES)
    assert not set(train.text) & set(test.text)


def test_model_learns(trained):
    m = trained["metrics"]
    assert m["accuracy"] > 0.9 and 0 < m["f1_macro"] <= 1
    cm = np.array(m["confusion_matrix"])
    assert cm.shape == (4, 4) and cm.sum() == m["n_samples"]


def test_train_save_load_classify_roundtrip():
    dc.train_model("Naive Bayes", save=True)
    assert dc.load_meta()["algorithm"] == "Naive Bayes"
    res = dc.classify_document("Resume\nWork Experience\nEducation BSc\nSkills Python SQL\nReferences available upon request")
    assert res["category"] == "Resume" and abs(sum(res["probabilities"].values()) - 1) < 0.01
    dc.train_model("Logistic Regression", save=True)


def test_unknown_algorithm_rejected():
    with pytest.raises(ValueError):
        dc.build_pipeline("Magic")


def test_evaluation_helpers(trained):
    m = trained["metrics"]
    assert len(model_evaluation.per_class_table(m)) == 4
    assert model_evaluation.confusion_figure(m) is not None


def test_automl_compares_all_algorithms_and_reports_time():
    res = automl.run_experiments(list(dc.ALGORITHMS), cv_folds=3)
    assert {r["Algorithm"] for r in res["rows"]} == set(dc.ALGORITHMS)
    assert all(r["Training time (s)"] >= 0 for r in res["rows"]) and res["best"] in dc.ALGORITHMS
    meta = automl.activate(res, res["best"])
    assert meta["source"] == "AutoML Experiments page"
    dc.train_model("Logistic Regression", save=True)


def test_automl_needs_an_algorithm():
    with pytest.raises(ValueError):
        automl.run_experiments([])


# ------------------------------------------------------------------ vision (post-processing + failure modes)
def test_top_predictions_and_groups():
    probs = np.array([0.1, 0.6, 0.05, 0.25])
    top = vision.top_predictions(probs, ["a", "laptop", "c", "d"], 2)
    assert top[0]["label"] == "laptop" and top[1]["label"] == "d"
    assert vision.broad_category("laptop") == "Electronics" and vision.broad_category("zzz") is None


def test_predict_with_fake_model():
    fake = vision.VisionModel("fake", ["cat", "dog"], lambda img, size=None: np.array([0.2, 0.8]), 10, 0.1, lambda n: 1)
    res = vision.predict(Image.new("RGB", (10, 10)), fake, top_k=1)
    assert res["predictions"][0]["label"] == "dog" and res["latency_ms"] >= 0
    assert b"dog" in vision.results_to_csv(res, "=bad.png")


def test_vision_reports_missing_ultralytics_cleanly():
    try:
        import ultralytics  # noqa: F401
        pytest.skip("Ultralytics is installed here")
    except ImportError:
        with pytest.raises(vision.VisionDependencyError, match="pip install"):
            vision.load_classifier()
        with pytest.raises(vision.VisionDependencyError, match="pip install"):
            vision.load_detector()


def test_draw_boxes_and_detection_csv():
    img = Image.new("RGB", (200, 100), "white")
    dets = [{"label": "person", "confidence": 0.9, "box": [10, 10, 90, 90]},
            {"label": "car", "confidence": 0.5, "box": [100, 20, 190, 80]}]
    out = vision.draw_boxes(img, dets)
    assert out.size == img.size and out.tobytes() != img.tobytes()   # boxes were drawn on a copy
    assert img.getpixel((10, 10)) == (255, 255, 255)                 # the original is untouched
    csv_text = vision.results_to_csv({"mode": "detect", "detections": dets, "model": "m", "latency_ms": 1}, "=x").decode("utf-8-sig")
    assert "person,0.9000,10,10,90,90" in csv_text and "'=x" in csv_text


def test_model_inventory_lists_four_files():
    rows = vision.model_inventory()
    assert {r["File"] for r in rows} == {"craft_mlt_25k.pth", "english_g2.pth", "yolo26n-cls.pt", "yolo26n.pt"}


def test_vision_rejects_corrupt_image():
    with pytest.raises(vision.VisionError):
        vision.open_image(b"garbage")


def test_edge_benchmark_with_fake_model():
    calls = []
    fake = vision.VisionModel("fake", ["a", "b"], lambda img, size=None: np.array([0.3, 0.7]), 2_500_000, 10.0,
                              lambda n: calls.append(n) or 4)
    res = hilens_demo.benchmark_resolutions(fake, Image.new("RGB", (64, 64)), runs=2)
    assert [r["Input size"] for r in res["rows"]] == ["224x224", "160x160", "112x112"]
    assert calls == [1, 4]            # limited to 1 thread, then restored to the previous value


# ------------------------------------------------------------------ cloud adapters
def test_everything_disabled_by_default(monkeypatch):
    monkeypatch.delenv("ENABLE_HUAWEI_CLOUD", raising=False)
    assert OBSAdapter().status() == base.DISABLED
    with pytest.raises(base.CloudNotAvailable):
        OBSAdapter().test_connection()


def test_enabled_without_credentials(monkeypatch):
    monkeypatch.setenv("ENABLE_HUAWEI_CLOUD", "true")
    for k in ("HUAWEI_AK", "HUAWEI_SK", "HUAWEI_REGION", "HUAWEI_PROJECT_ID"):
        monkeypatch.delenv(k, raising=False)
    assert OBSAdapter().status() == base.NO_CREDENTIALS


def test_configured_is_never_reported_as_connected(monkeypatch):
    monkeypatch.setenv("ENABLE_HUAWEI_CLOUD", "true")
    for k in ("HUAWEI_AK", "HUAWEI_SK", "HUAWEI_REGION", "HUAWEI_PROJECT_ID"):
        monkeypatch.setenv(k, "x")
    monkeypatch.setattr(base, "module_available", lambda name: True)
    assert OBSAdapter().status() == base.UNVERIFIED       # configured is not the same as connected
    monkeypatch.setattr(base, "module_available", lambda name: False)
    assert OBSAdapter().status() == base.NO_SDK


def test_documentation_only_adapters_say_so_and_secrets_never_appear(monkeypatch):
    monkeypatch.setenv("HUAWEI_SK", "SUPERSECRET")
    monkeypatch.setenv("HUAWEI_AK", "SUPERACCESS")
    monkeypatch.setenv("ENABLE_HUAWEI_CLOUD", "true")
    for adapter in (HiLensAdapter(), ModelArtsAdapter()):
        assert adapter.status() == base.NOT_IMPLEMENTED       # honest: no call exists, so never "connected"
        assert not adapter.can_test()
    shown = repr(base.load_config()) + repr(HuaweiNLPAdapter().config)
    assert "SUPERSECRET" not in shown and "SUPERACCESS" not in shown   # secrets never appear in repr/logs


def test_implemented_adapters_are_disabled_by_default(monkeypatch):
    monkeypatch.delenv("ENABLE_HUAWEI_CLOUD", raising=False)
    assert HuaweiNLPAdapter().status() == base.DISABLED
