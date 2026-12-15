"""Local OCR and structured field extraction.

Two interchangeable local engines are supported:
  * EasyOCR   (PyTorch). Text DETECTION uses the CRAFT model (craft_mlt_25k.pth) and text
              RECOGNITION uses english_g2.pth. Both files live in models/pretrained/.
  * RapidOCR  (ONNX, lightweight fallback with bundled models; used if EasyOCR is not installed)
Everything runs inside this application. No Huawei Cloud or other OCR API is called.
"""
from __future__ import annotations

import csv
import io
import re
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageOps

from config.settings import (
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIDE,
    MAX_PDF_PAGES,
    MIN_EMBEDDED_PDF_CHARS,
    OCR_CANVAS_SIZE,
    OCR_ENGINE,
    OCR_LANGUAGES,
    PRETRAINED_DIR,
)
from utils.helpers import get_logger
from utils.memory import load_exclusive

logger = get_logger("ocr")

FIELD_NAMES = ["Invoice Number", "Customer Name", "Date", "Total Amount", "Email", "Phone"]


# ----------------------------------------------------------------------------
# Errors and result container
# ----------------------------------------------------------------------------
class OCRError(Exception):
    """A problem the user can understand (bad file, model could not load, ...)."""


class OCRDependencyError(OCRError):
    """A required library is not installed."""


@dataclass
class OCRResult:
    text: str
    fields: dict
    pages: list = field(default_factory=list)   # one dict per page
    avg_confidence: Optional[float] = None       # None when only embedded PDF text was used
    seconds: float = 0.0
    notes: list = field(default_factory=list)
    engine: str = ""


# ----------------------------------------------------------------------------
# Loading libraries / models
# ----------------------------------------------------------------------------
def _import_pdf_library():
    try:
        import pymupdf  # newer name
        return pymupdf
    except ImportError:
        pass
    try:
        import fitz  # older name of the same library
        return fitz
    except ImportError as exc:
        raise OCRDependencyError("PDF support needs PyMuPDF. Run: pip install PyMuPDF") from exc


class _EasyReader:
    name = "EasyOCR (CRAFT detector + english_g2 recognizer)"

    def __init__(self, reader):
        self._reader = reader

    def readtext(self, arr, detail=1, paragraph=False, canvas_size=None):
        # canvas_size: size CRAFT works at. Smaller is faster; larger reads smaller text.
        return self._reader.readtext(arr, detail=detail, paragraph=paragraph,
                                     canvas_size=canvas_size or OCR_CANVAS_SIZE)


class _RapidReader:
    name = "RapidOCR (ONNX)"

    def __init__(self, engine):
        self._engine = engine

    def readtext(self, arr, detail=1, paragraph=False, canvas_size=None):
        result, _ = self._engine(arr)
        return [(box, text, float(score)) for box, text, score in (result or [])]


def _build_easyocr():
    import easyocr  # may raise ImportError

    logger.info("Loading EasyOCR (CRAFT + recognizer) from %s", PRETRAINED_DIR)
    try:
        PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    # model_storage_directory: EasyOCR looks here first, so the CRAFT file you provided is used
    # (it must have the official name craft_mlt_25k.pth). A missing file is downloaded.
    return _EasyReader(easyocr.Reader(OCR_LANGUAGES, gpu=False, verbose=False,
                                      model_storage_directory=str(PRETRAINED_DIR), download_enabled=True))


def _build_rapidocr():
    from rapidocr_onnxruntime import RapidOCR  # may raise ImportError

    logger.info("Loading RapidOCR (ONNX)")
    return _RapidReader(RapidOCR())


_BUILDERS = {"easyocr": _build_easyocr, "rapidocr": _build_rapidocr}


def available_engines() -> list[str]:
    """OCR engines whose packages are installed (checked without importing them)."""
    import importlib.util
    found = []
    if importlib.util.find_spec("easyocr"):
        found.append("easyocr")
    if importlib.util.find_spec("rapidocr_onnxruntime"):
        found.append("rapidocr")
    return found


def _build_reader(engine: str | None = None):
    """engine: 'easyocr' | 'rapidocr' | None/'auto' (EasyOCR if installed, else RapidOCR)."""
    choice = (engine or OCR_ENGINE or "auto").lower()
    order = [_BUILDERS[choice]] if choice in _BUILDERS else [_build_easyocr, _build_rapidocr]
    last_error: Exception | None = None
    for builder in order:
        try:
            return builder()
        except ImportError as exc:
            last_error = exc
        except Exception as exc:  # download problems, corrupt model files, ...
            logger.exception("OCR engine failed to load")
            raise OCRError(
                "Could not load the OCR engine. EasyOCR may need to download its recognition model "
                f"(about 15 MB) on first use, so check your internet connection. ({type(exc).__name__})"
            ) from exc
    raise OCRDependencyError(
        "The selected OCR engine is not installed. Run: pip install easyocr  (CRAFT, needs PyTorch)  "
        "or: pip install rapidocr-onnxruntime  (lightweight)."
    ) from last_error


def get_reader(engine: str | None = None):
    """Return the OCR engine, loading it on first use."""
    key = (engine or OCR_ENGINE or "auto").lower()
    return load_exclusive(f"ocr:{key}", lambda: _build_reader(key))


def engine_name(engine: str | None = None) -> str:
    return getattr(get_reader(engine), "name", "OCR engine")


# ----------------------------------------------------------------------------
# Image handling and OCR
# ----------------------------------------------------------------------------
def _open_image(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > MAX_IMAGE_PIXELS:
            raise OCRError("The image is too large (more than 50 megapixels).")
        img.load()  # forces decoding so truncated files fail here, not later
        return img
    except OCRError:
        raise
    except Exception as exc:
        raise OCRError("The image could not be read. It may be corrupted.") from exc


def _prepare(img: Image.Image) -> np.ndarray:
    img = ImageOps.exif_transpose(img)  # fix phone photos that are rotated
    img = img.convert("RGB")
    longest = max(img.size)
    if longest > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / longest
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    return np.array(img)


def _group_into_lines(items: list[dict]) -> list[str]:
    """Turn separate OCR boxes into text lines: same height -> same line, left to right."""
    if not items:
        return []
    items = sorted(items, key=lambda i: i["yc"])
    median_h = statistics.median(i["h"] for i in items) or 10
    lines: list[list[dict]] = [[items[0]]]
    line_y = items[0]["yc"]
    for it in items[1:]:
        if abs(it["yc"] - line_y) <= 0.6 * median_h:
            lines[-1].append(it)
            line_y = sum(i["yc"] for i in lines[-1]) / len(lines[-1])
        else:
            lines.append([it])
            line_y = it["yc"]
    return [" ".join(i["text"] for i in sorted(line, key=lambda i: i["x"])) for line in lines]


def _ocr_array(arr: np.ndarray, engine: str | None = None,
               canvas_size: int | None = None) -> tuple[str, list[float]]:
    """Run EasyOCR on one image. Returns (text, per-box confidences)."""
    extra = {"canvas_size": canvas_size} if canvas_size else {}
    raw = get_reader(engine).readtext(arr, detail=1, paragraph=False, **extra)
    items, confs = [], []
    for bbox, text, conf in raw:
        text = str(text).strip()
        if not text:
            continue
        xs = [float(p[0]) for p in bbox]
        ys = [float(p[1]) for p in bbox]
        items.append({"text": text, "x": min(xs), "yc": (min(ys) + max(ys)) / 2, "h": max(ys) - min(ys)})
        confs.append(float(conf))
    return "\n".join(_group_into_lines(items)), confs


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------
def process_document(data: bytes, ext: str, progress: Optional[Callable[[str], None]] = None,
                     engine: str | None = None, canvas_size: int | None = None) -> OCRResult:
    """OCR an image or PDF (already validated). `progress` receives status messages."""
    notify = progress or (lambda message: None)
    started = time.perf_counter()
    ext = ext.lower()
    texts: list[str] = []
    pages: list[dict] = []
    all_confs: list[float] = []
    notes: list[str] = []
    used_ocr = False

    if ext == ".pdf":
        pdf = _import_pdf_library()
        try:
            doc = pdf.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise OCRError("The PDF could not be opened. It may be corrupted.") from exc
        try:
            if doc.needs_pass:
                raise OCRError("This PDF is password-protected. Remove the password and try again.")
            if doc.page_count == 0:
                raise OCRError("The PDF has no pages.")
            limit = min(doc.page_count, MAX_PDF_PAGES)
            if doc.page_count > limit:
                notes.append(f"Only the first {limit} of {doc.page_count} pages were processed.")
            for index in range(limit):
                page = doc[index]
                notify(f"Reading page {index + 1} of {limit}...")
                embedded = page.get_text("text").strip()
                if len(embedded) >= MIN_EMBEDDED_PDF_CHARS:
                    texts.append(embedded)
                    pages.append({"Page": index + 1, "Method": "Embedded PDF text", "Characters": len(embedded), "Confidence": None})
                    continue
                notify(f"Running OCR on page {index + 1} (scanned page)...")
                pix = page.get_pixmap(matrix=pdf.Matrix(2, 2), alpha=False)
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                text, confs = _ocr_array(_prepare(img), engine, canvas_size)
                used_ocr = True
                texts.append(text)
                all_confs.extend(confs)
                pages.append({
                    "Page": index + 1, "Method": "OCR", "Characters": len(text),
                    "Confidence": round(sum(confs) / len(confs), 3) if confs else None,
                })
        finally:
            doc.close()
    else:
        notify("Opening image...")
        img = _open_image(data)
        notify("Running OCR (the first run is slower while the model loads)...")
        text, confs = _ocr_array(_prepare(img), engine, canvas_size)
        used_ocr = True
        texts.append(text)
        all_confs.extend(confs)
        pages.append({
            "Page": 1, "Method": "OCR", "Characters": len(text),
            "Confidence": round(sum(confs) / len(confs), 3) if confs else None,
        })

    full_text = "\n\n".join(t for t in texts if t).strip()
    notify("Detecting invoice fields...")
    fields = extract_fields(full_text)
    seconds = time.perf_counter() - started
    logger.info("Processed %s: %d page(s), %d characters, %.1fs", ext, len(pages), len(full_text), seconds)
    return OCRResult(
        text=full_text,
        fields=fields,
        pages=pages,
        avg_confidence=round(sum(all_confs) / len(all_confs), 3) if all_confs else None,
        seconds=round(seconds, 2),
        notes=notes,
        engine=engine_name(engine) if used_ocr else "PDF embedded text (no OCR needed)",
    )


def render_preview(data: bytes, ext: str) -> Image.Image:
    """Image used for the on-screen preview (first page for PDFs)."""
    if ext.lower() == ".pdf":
        pdf = _import_pdf_library()
        try:
            doc = pdf.open(stream=data, filetype="pdf")
            try:
                if doc.needs_pass or doc.page_count == 0:
                    raise OCRError("PDF preview is not available for this file.")
                pix = doc[0].get_pixmap(matrix=pdf.Matrix(1.3, 1.3), alpha=False)
                return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            finally:
                doc.close()
        except OCRError:
            raise
        except Exception as exc:
            raise OCRError("PDF preview is not available for this file.") from exc
    return ImageOps.exif_transpose(_open_image(data)).convert("RGB")


# ----------------------------------------------------------------------------
# Field extraction (rule-based, best effort)
# ----------------------------------------------------------------------------
_MONTHS = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_DATE_PATTERNS = [
    r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b",
    r"\b\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b",
    rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS}\.?,?\s+\d{{2,4}}\b",
    rf"\b{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{2,4}}\b",
]
_AMOUNT = re.compile(r"(?:[$€£]|Rs\.?|PKR|USD|EUR|GBP)?\s?\d[\d,]*(?:\.\d{1,2})?", re.I)
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
# OCR often drops the dot before the ending: "name@mailcom" -> "name@mail.com"
_EMAIL_NODOT = re.compile(r"([A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]{2,}?)(com|org|net|edu|gov|pk|uk)\b", re.I)
_TOTAL_RULES = [  # (priority, pattern): higher priority wins; later lines win ties
    (4, re.compile(r"grand\s*total", re.I)),
    (4, re.compile(r"(?:total|amount|balance)\s*due", re.I)),
    (3, re.compile(r"total\s*amount|amount\s*payable|net\s*payable", re.I)),
    (1, re.compile(r"\btotal\b", re.I)),
]
_TOTAL_EXCLUDE = re.compile(r"sub\s*-?\s*total|total\s*(?:tax|vat|gst|discount|items|qty|quantity)", re.I)
_NAME_LABELS = [
    r"bill(?:ed)?\s*to", r"customer\s*name", r"customer", r"client\s*name", r"client",
    r"sold\s*to", r"name",
]
_NAME_STOP = re.compile(r"\s+(?:Date|Invoice|Inv|Phone|Tel|Mobile|Email|E-mail|Total|Due|Address)\b", re.I)


def _lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def _find_invoice_number(text: str) -> Optional[str]:
    m = re.search(r"\b(INV[-/_ ]?[A-Z0-9]*\d[A-Z0-9\-/]*)", text, re.I)  # e.g. INV-1024
    if m:
        return m.group(1).replace(" ", "")
    pattern = re.compile(
        r"\b(?:invoice|inv)\b[\s.]*(?:no|number|num|id|#)?[\s.:#\-]*([A-Z0-9]+(?:[-/][A-Z0-9]+)*)", re.I
    )
    for m in pattern.finditer(text):
        if any(ch.isdigit() for ch in m.group(1)):  # must contain a digit, not a word like "Date"
            return m.group(1)
    return None


def _first_date(text: str) -> Optional[str]:
    hits = []
    for pat in _DATE_PATTERNS:
        for m in re.finditer(pat, text, re.I):
            hits.append((m.start(), m.group(0)))
    return min(hits)[1] if hits else None


def _find_date(text: str) -> Optional[str]:
    lines = _lines(text)
    for i, line in enumerate(lines):  # prefer a date next to a "Date" label (but not "Due Date")
        if re.search(r"date", line, re.I) and not re.search(r"due\s*date", line, re.I):
            found = _first_date(line) or (_first_date(lines[i + 1]) if i + 1 < len(lines) else None)
            if found:
                return found
    return _first_date(text)


def _find_total(text: str) -> Optional[str]:
    lines = _lines(text)
    best = None  # (priority, line_index, amount)
    for i, line in enumerate(lines):
        if _TOTAL_EXCLUDE.search(line):
            continue
        for priority, rule in _TOTAL_RULES:
            m = rule.search(line)
            if not m:
                continue
            amounts = _AMOUNT.findall(line[m.end():])
            if not amounts and i + 1 < len(lines):
                amounts = _AMOUNT.findall(lines[i + 1])[:1]
            amounts = [a.strip() for a in amounts if any(c.isdigit() for c in a)]
            if amounts:
                candidate = (priority, i, amounts[-1])
                if best is None or candidate[:2] > best[:2]:
                    best = candidate
            break  # highest-priority rule for this line already tried
    return best[2] if best else None


def _find_customer(text: str) -> Optional[str]:
    lines = _lines(text)
    for label in _NAME_LABELS:
        rx = re.compile(rf"^\W*{label}\b\s*[:\-]?\s*(.*)$", re.I)
        for i, line in enumerate(lines):
            m = rx.match(line)
            if not m:
                continue
            value = m.group(1).strip()
            if not value and i + 1 < len(lines):
                value = lines[i + 1].strip()  # name sits on the line below the label
            value = _NAME_STOP.split(value, maxsplit=1)[0].strip(" :-,.")
            if 2 <= len(value) <= 60 and re.search(r"[A-Za-z]", value) and "@" not in value:
                return value
    return None


def _find_phone(text: str) -> Optional[str]:
    candidates = []
    for m in re.finditer(r"\+?\(?\d[\d\s().\-]{7,}\d", text):
        raw = m.group(0).strip()
        digits = re.sub(r"\D", "", raw)
        if not 9 <= len(digits) <= 15:
            continue
        if any(re.fullmatch(p, raw) for p in _DATE_PATTERNS):
            continue
        before = text[max(0, m.start() - 20):m.start()]
        labelled = bool(re.search(r"(?:phone|tel|mobile|cell|contact|call)\W*$", before, re.I))
        candidates.append((not labelled, m.start(), raw))
    return min(candidates)[2] if candidates else None


def extract_fields(text: str) -> dict:
    """Find common invoice fields. A missing field is None (shown as 'Not found')."""
    if not text or not text.strip():
        return {name: None for name in FIELD_NAMES}
    email = _EMAIL.search(text)
    email_value = email.group(0) if email else None
    if not email_value:
        repaired = _EMAIL_NODOT.search(text)
        if repaired:
            email_value = f"{repaired.group(1)}.{repaired.group(2).lower()}"
    return {
        "Invoice Number": _find_invoice_number(text),
        "Customer Name": _find_customer(text),
        "Date": _find_date(text),
        "Total Amount": _find_total(text),
        "Email": email_value,
        "Phone": _find_phone(text),
    }


# ----------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------
def _csv_safe(value) -> str:
    """Stop spreadsheet formula injection: text starting with = or @ (or +/- not followed by a digit)."""
    value = str(value)
    if value[:1] in ("=", "@") or (value[:1] in ("+", "-") and not value[1:2].isdigit()):
        return "'" + value
    return value


def fields_to_csv(result: OCRResult, filename: str) -> bytes:
    """Structured results as CSV (UTF-8 with BOM so Excel opens it correctly)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Field", "Value"])
    for name in FIELD_NAMES:
        writer.writerow([name, _csv_safe(result.fields.get(name) or "Not found")])
    writer.writerow(["Source file", _csv_safe(filename)])
    writer.writerow(["Processed at", datetime.now().isoformat(timespec="seconds")])
    writer.writerow(["Pages processed", len(result.pages)])
    writer.writerow(["Characters extracted", len(result.text)])
    writer.writerow([
        "Average OCR confidence",
        f"{result.avg_confidence:.2f}" if result.avg_confidence is not None else "n/a (embedded PDF text)",
    ])
    return buffer.getvalue().encode("utf-8-sig")
