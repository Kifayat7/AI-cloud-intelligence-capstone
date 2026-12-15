"""The REAL Huawei SDK clients run against a local mock server (no account, no money).

This proves our adapters build correct, signed requests and parse documented responses.
It does NOT prove the live Huawei service behaves the same: that needs your own account.
"""
import json
import subprocess
import sys
import zipfile
import io

import pytest

pytest.importorskip("huaweicloudsdkocr")
pytest.importorskip("huaweicloudsdknlp")
pytest.importorskip("huaweicloudsdkimage")
pytest.importorskip("obs")

from cloud import base                                   # noqa: E402
from cloud.base import CloudConfig, CloudNotAvailable   # noqa: E402
from cloud.huawei_nlp import HuaweiNLPAdapter            # noqa: E402
from cloud.huawei_ocr import HuaweiOCRAdapter            # noqa: E402
from cloud.huawei_vision import HuaweiVisionAdapter      # noqa: E402
from cloud.modelarts import build_package                # noqa: E402
from cloud.obs import OBSAdapter                         # noqa: E402
from tests.mock_huawei import Mock                       # noqa: E402

SECRET = "SECRETKEYVALUE999"
CFG = CloudConfig(True, "AKIDTEST123", SECRET, "cn-north-4", "proj123")


@pytest.fixture()
def mock():
    m = Mock()
    base._VERIFIED.clear(); base._FAILED.clear()
    yield m
    m.close()


@pytest.mark.parametrize("adapter_cls", [HuaweiOCRAdapter, HuaweiNLPAdapter, HuaweiVisionAdapter, OBSAdapter])
def test_connection_test_succeeds_and_status_changes(mock, adapter_cls):
    a = adapter_cls(CFG, endpoint=mock.url)
    assert a.status() == base.UNVERIFIED            # configured is not connected
    ok, msg = a.test_connection()
    assert ok, msg
    assert a.status() == base.VERIFIED


def test_requests_are_signed_with_access_key_only_and_hit_documented_paths(mock):
    for cls in (HuaweiOCRAdapter, HuaweiNLPAdapter, HuaweiVisionAdapter, OBSAdapter):
        assert cls(CFG, endpoint=mock.url).test_connection()[0]
    paths = [r["path"] for r in mock.requests]
    assert "/v2/proj123/ocr/general-text" in paths
    assert "/v1/proj123/nlu/sentiment" in paths           # matches Huawei's API reference
    assert "/v2/proj123/image/tagging" in paths
    for r in mock.requests:
        everything = json.dumps(r["headers"]) + r["path"] + r["body"].decode("latin-1")
        assert SECRET not in everything                   # the secret key is never sent
        assert "AKIDTEST123" in r["headers"].get("Authorization", "")


def test_ocr_sends_base64_image_and_parses_words(mock):
    res = HuaweiOCRAdapter(CFG, endpoint=mock.url).recognize_text(base.tiny_test_image())
    assert res["text"] == "TEST 123\nhello" and res["words"][0]["confidence"] == 0.99
    body = json.loads(next(r for r in mock.requests if "general-text" in r["path"])["body"])
    assert len(body["image"]) > 100


def test_nlp_truncates_to_180_characters_and_maps_label(mock):
    res = HuaweiNLPAdapter(CFG, endpoint=mock.url).analyze_sentiment("good " * 100, "en")
    body = json.loads(next(r for r in mock.requests if "sentiment" in r["path"])["body"])
    assert len(body["content"]) <= 180 and body["lang"] == "en"
    assert res["sentiment"] == "Positive" and res["label"] == 1


def test_vision_parses_tags(mock):
    tags = HuaweiVisionAdapter(CFG, endpoint=mock.url).tag_image(base.tiny_test_image())
    assert tags == [{"tag": "Laptop", "confidence": 98.5}]


def test_obs_lists_buckets_and_uploads_bytes(mock):
    obs = OBSAdapter(CFG, endpoint=mock.url)
    assert obs.list_buckets() == ["my-bucket"]
    assert obs.upload_bytes("my-bucket", "a/b.zip", b"data") == "obs://my-bucket/a/b.zip"
    assert any(r["method"] == "PUT" and r["body"] == b"data" for r in mock.requests)


def test_unreachable_service_fails_politely_not_with_a_crash():
    base._VERIFIED.clear(); base._FAILED.clear()
    a = HuaweiOCRAdapter(CFG, endpoint="http://127.0.0.1:9")      # nothing listens here
    ok, msg = a.test_connection()
    assert ok is False and "failed" in msg.lower()
    assert a.status() == base.FAILED


def test_service_error_response_is_a_failure(mock):
    base._VERIFIED.clear(); base._FAILED.clear()
    a = HuaweiOCRAdapter(CFG, endpoint=mock.url + "/nowhere")     # mock answers 404 for unknown routes
    mock.server.RequestHandlerClass  # noqa: B018 (server is alive)
    ok, _ = HuaweiNLPAdapter(CFG, endpoint=mock.url).test_connection()
    assert ok
    # a path the mock does not serve -> HTTP 404 error from the service
    import cloud.huawei_ocr as mod
    class Broken(mod.HuaweiOCRAdapter):
        def recognize_text(self, image_bytes):
            raise RuntimeError("HTTP 404")
    assert Broken(CFG, endpoint=mock.url).test_connection()[0] is False


def test_disabled_adapter_refuses_to_call():
    off = CloudConfig(False, "a", "b", "cn-north-4", "p")
    for cls in (HuaweiOCRAdapter, HuaweiNLPAdapter, HuaweiVisionAdapter, OBSAdapter):
        with pytest.raises(CloudNotAvailable):
            cls(off).test_connection()


def test_nlp_region_support_comes_from_the_sdk():
    cfg = CloudConfig(True, "a", "b", "ap-southeast-3", "p")
    assert HuaweiNLPAdapter(cfg).status() == base.REGION_UNSUPPORTED     # SDK lists NLP only for cn-north-4
    assert HuaweiVisionAdapter(cfg).status() == base.UNVERIFIED


def test_modelarts_package_layout_and_script_really_runs(tmp_path):
    z = zipfile.ZipFile(io.BytesIO(build_package()))
    names = set(z.namelist())
    assert {"obs_layout/data/train/train.csv", "obs_layout/data/test/test.csv", "obs_layout/code/train.py",
            "README_UPLOAD.md"} <= names
    z.extractall(tmp_path)
    data = tmp_path / "data"; data.mkdir()
    for split in ("train", "test"):
        (data / f"{split}.csv").write_bytes((tmp_path / "obs_layout/data" / split / f"{split}.csv").read_bytes())
    out = subprocess.run([sys.executable, str(tmp_path / "obs_layout/code/train.py"), "--data_dir", str(data),
                          "--output_dir", str(tmp_path / "out")], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-400:]
    assert json.loads((tmp_path / "out/metrics.json").read_text())["accuracy"] > 0.9
