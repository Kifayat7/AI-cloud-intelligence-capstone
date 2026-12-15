"""Central configuration. Secrets come from environment variables only (never hard-coded)."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")  # does nothing if .env is absent (e.g. on Streamlit Cloud)

# ---- App text ----
APP_TITLE = "AI-Powered Cloud Intelligence System"
APP_SUBTITLE = "Powered by Huawei Cloud  •  OCR  •  NLP  •  Vision  •  ModelArts"

# ---- Folders / files ----
UPLOAD_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"
MODEL_DIR = BASE_DIR / "models" / "saved_models"
DATASET_DIR = BASE_DIR / "dataset"
TRAIN_CSV = DATASET_DIR / "train" / "train.csv"
TEST_CSV = DATASET_DIR / "test" / "test.csv"
MODEL_FILE = MODEL_DIR / "document_classifier.joblib"
MODEL_META_FILE = MODEL_DIR / "document_classifier_meta.json"
METRICS_FILE = RESULTS_DIR / "metrics.json"
LOG_FILE = RESULTS_DIR / "app.log"

# ---- Upload limits ----
MAX_FILE_SIZE_MB = 10
ALLOWED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_TEXT_CHARS = 20_000

# ---- OCR ----
OCR_ENGINE = os.getenv("OCR_ENGINE", "auto").strip().lower()  # auto | easyocr | rapidocr
OCR_LANGUAGES = ["en"]
MAX_PDF_PAGES = 5
MAX_IMAGE_SIDE = 2000
MAX_IMAGE_PIXELS = 50_000_000
MIN_EMBEDDED_PDF_CHARS = 30
# EasyOCR/CRAFT working size: smaller = faster, larger = reads smaller text. (EasyOCR default is 2560.)
OCR_CANVAS_SIZE = int(os.getenv("OCR_CANVAS_SIZE", "1280"))
OCR_DETAIL_LEVELS = {"Fast (1024)": 1024, "Balanced (1280)": 1280, "Detailed (2560, slow)": 2560}

# ---- Pretrained models (files live in models/pretrained/) ----
PRETRAINED_DIR = BASE_DIR / "models" / "pretrained"
PRETRAINED_MODELS = {
    "ocr_detector": {
        "file": "craft_mlt_25k.pth", "role": "OCR: finds where text is (CRAFT)", "used_by": "Document Analysis",
        "license": "CRAFT: MIT; EasyOCR: Apache-2.0 (check upstream)",
        "md5": "2f8227d2def4037cdb3b34389dcf9ec1",  # official EasyOCR checksum
    },
    "ocr_recognizer": {
        "file": "english_g2.pth", "role": "OCR: reads the text (EasyOCR English recognizer)",
        "used_by": "Document Analysis", "license": "EasyOCR: Apache-2.0 (check upstream)",
        "md5": "5864788e1821be9e454ec108d61b887d",
    },
    "classifier": {
        "file": "yolo26n-cls.pt", "role": "Image classification (YOLO26n-cls, ImageNet 1,000 classes)",
        "used_by": "Image Recognition, Edge demo", "license": "Ultralytics AGPL-3.0",
        "md5": "72af31942e586ed178ce744c8f7e328c",  # checksum of the file this project was tested with
    },
    "detector": {
        "file": "yolo26n.pt", "role": "Object detection (YOLO26n, COCO 80 classes)",
        "used_by": "Image Recognition, Edge demo", "license": "Ultralytics AGPL-3.0",
        "md5": "cf3cca69f04cf639bafdeb2644bd0843",  # checksum of the file this project was tested with
    },
}

# ---- Models ----
SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
# Optional extra model, OFF by default (the project's three main models are the ones above).
USE_TRANSFORMERS = os.getenv("USE_TRANSFORMERS", "false").strip().lower() == "true"
# Keep only one heavy model in memory at a time (important on free cloud hosting)
LOW_MEMORY_MODE = os.getenv("LOW_MEMORY_MODE", "true").strip().lower() == "true"

DOC_CATEGORIES = ["Invoice", "Resume", "Receipt", "Application Form"]


def ensure_directories() -> None:
    """Create working folders if they do not exist."""
    for folder in (UPLOAD_DIR, RESULTS_DIR, MODEL_DIR, DATASET_DIR / "train", DATASET_DIR / "test"):
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass  # read-only file system: the app still runs, it just cannot save files


# ---- Huawei Cloud (disabled by default) ----
def _env(name: str) -> str:
    return os.getenv(name, "").strip()


HUAWEI_SERVICES = ["OBS", "OCR", "NLP", "Vision", "ModelArts", "HiLens"]


def huawei_status() -> dict:
    """Safe summary of the configuration. Booleans only, never secret values."""
    enabled = _env("ENABLE_HUAWEI_CLOUD").lower() == "true"
    credentials_present = all(
        _env(k) for k in ("HUAWEI_AK", "HUAWEI_SK", "HUAWEI_REGION", "HUAWEI_PROJECT_ID")
    )
    return {"enabled": enabled, "credentials_present": credentials_present}
