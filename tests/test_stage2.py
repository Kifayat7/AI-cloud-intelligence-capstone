"""Stage 2 tests. Run from the project root:  python -m pytest -v

EasyOCR itself is replaced by a small fake reader so these tests run in seconds and
need no model download. They verify everything around the OCR engine.
"""
import io

import pytest
from PIL import Image

from modules import ocr
from utils.validators import validate_upload

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 50
INVOICE = """INVOICE
Invoice No: INV-1024
Date: 05-12-2026
Bill To:
ABC Company
Email: billing@abccompany.com
Phone: +1 415 555 0134
Subtotal: $450.00
Tax: $0.00
Total: $450.00"""


# ---------------------------------------------------------------- validation
def test_valid_png():
    assert validate_upload("a.png", PNG).ok


@pytest.mark.parametrize("name,data", [
    ("a.txt", b"hello"), ("a.exe", b"MZ"), ("noext", PNG),
])
def test_rejects_bad_extension(name, data):
    assert not validate_upload(name, data).ok


def test_rejects_empty():
    assert not validate_upload("a.png", b"").ok


def test_rejects_fake_png():
    assert not validate_upload("a.png", b"this is not a png").ok


def test_rejects_too_big(monkeypatch):
    monkeypatch.setattr("utils.validators.MAX_FILE_SIZE_MB", 0.0001)
    assert not validate_upload("a.png", PNG + b"0" * 500).ok


# ---------------------------------------------------------------- field extraction
def test_all_fields_found():
    f = ocr.extract_fields(INVOICE)
    assert f["Invoice Number"] == "INV-1024"
    assert f["Customer Name"] == "ABC Company"
    assert f["Date"] == "05-12-2026"
    assert f["Total Amount"] == "$450.00"          # not the subtotal
    assert f["Email"] == "billing@abccompany.com"
    assert f["Phone"] == "+1 415 555 0134"


def test_empty_text_gives_none_everywhere():
    assert all(v is None for v in ocr.extract_fields("   ").values())


def test_total_prefers_grand_total_and_ignores_subtotal():
    f = ocr.extract_fields("Subtotal 100.00\nTotal 100.00\nGrand Total: $118.00")
    assert f["Total Amount"] == "$118.00"


def test_total_on_next_line():
    assert ocr.extract_fields("Amount Due\n$99.50")["Total Amount"] == "$99.50"


def test_customer_same_line_and_stops_at_next_field():
    f = ocr.extract_fields("Customer: John Smith Date: 01/02/2026")
    assert f["Customer Name"] == "John Smith"


def test_invoice_number_label_style_and_no_false_word():
    assert ocr.extract_fields("Invoice Number: 2026/0045")["Invoice Number"] == "2026/0045"
    assert ocr.extract_fields("Invoice\nDate 5 March 2026")["Invoice Number"] is None


@pytest.mark.parametrize("text,expected", [
    ("Date: 2026-12-05", "2026-12-05"),
    ("Invoice date 5 March 2026", "5 March 2026"),
    ("Due Date: 01/01/2027\nDate: 05/12/2026", "05/12/2026"),
    ("March 5, 2026", "March 5, 2026"),
])
def test_dates(text, expected):
    assert ocr.extract_fields(text)["Date"] == expected


def test_date_is_not_mistaken_for_phone():
    assert ocr.extract_fields("Date: 05-12-2026")["Phone"] is None


def test_no_fields_in_random_text():
    f = ocr.extract_fields("hello world nothing here")
    assert all(v is None for v in f.values())


# ---------------------------------------------------------------- line grouping
def test_boxes_are_grouped_into_lines_left_to_right():
    items = [
        {"text": "$450", "x": 300, "yc": 102, "h": 20},
        {"text": "Total", "x": 10, "yc": 100, "h": 20},
        {"text": "Next", "x": 10, "yc": 160, "h": 20},
    ]
    assert ocr._group_into_lines(items) == ["Total $450", "Next"]


# ---------------------------------------------------------------- pipeline with a fake reader
class FakeReader:
    """Mimics easyocr.Reader.readtext: returns [(bbox, text, confidence), ...]."""
    def readtext(self, arr, detail=1, paragraph=False):
        out, y = [], 20
        for line in INVOICE.splitlines():
            label, _, value = line.partition(": ")
            parts = [label + (":" if value else "")] + ([value] if value else [])
            x = 10
            for p in parts:
                bbox = [[x, y], [x + 100, y], [x + 100, y + 20], [x, y + 20]]
                out.append((bbox, p, 0.9))
                x += 250
            y += 40
        return out


@pytest.fixture
def fake_reader(monkeypatch):
    monkeypatch.setattr(ocr, "get_reader", lambda engine=None: FakeReader())


def _png_bytes(size=(300, 300)):
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, "PNG")
    return buf.getvalue()


def test_image_pipeline(fake_reader):
    res = ocr.process_document(_png_bytes(), ".png")
    assert "INV-1024" in res.text
    assert res.fields["Total Amount"] == "$450.00"
    assert res.avg_confidence == pytest.approx(0.9)
    assert res.pages[0]["Method"] == "OCR"


def test_corrupt_image_gives_friendly_error():
    with pytest.raises(ocr.OCRError):
        ocr.process_document(b"\x89PNG\r\n\x1a\nbroken", ".png")


def _pdf_with_text(text):
    pdf = ocr._import_pdf_library()
    doc = pdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


def test_pdf_with_embedded_text_skips_ocr(monkeypatch):
    monkeypatch.setattr(ocr, "get_reader", lambda engine=None: (_ for _ in ()).throw(AssertionError("OCR must not run")))
    res = ocr.process_document(_pdf_with_text("Invoice No: INV-2000\nTotal: $75.00\nThis is a real text PDF page."), ".pdf")
    assert res.pages[0]["Method"] == "Embedded PDF text"
    assert res.fields["Invoice Number"] == "INV-2000"
    assert res.avg_confidence is None


def test_scanned_pdf_uses_ocr(fake_reader):
    pdf = ocr._import_pdf_library()
    img = io.BytesIO(); Image.new("RGB", (400, 400), "white").save(img, "PNG")
    doc = pdf.open(); page = doc.new_page(); page.insert_image(page.rect, stream=img.getvalue())
    data = doc.tobytes(); doc.close()
    res = ocr.process_document(data, ".pdf")
    assert res.pages[0]["Method"] == "OCR"
    assert res.fields["Invoice Number"] == "INV-1024"


def test_pdf_page_limit(monkeypatch):
    monkeypatch.setattr(ocr, "MAX_PDF_PAGES", 2)
    pdf = ocr._import_pdf_library()
    doc = pdf.open()
    for i in range(4):
        doc.new_page().insert_text((72, 72), f"Page {i + 1} " + "text " * 20)
    data = doc.tobytes(); doc.close()
    res = ocr.process_document(data, ".pdf")
    assert len(res.pages) == 2 and res.notes


def test_corrupt_pdf_gives_friendly_error():
    with pytest.raises(ocr.OCRError):
        ocr.process_document(b"%PDF-1.4 garbage", ".pdf")


def test_missing_ocr_engines_report_install_hint(monkeypatch):
    import builtins
    from utils import memory
    real_import = builtins.__import__
    def fake_import(name, *a, **k):
        if name in ("easyocr", "rapidocr_onnxruntime"):
            raise ImportError("not installed")
        return real_import(name, *a, **k)
    memory.unload_all()
    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ocr.OCRDependencyError, match="pip install"):
        ocr.get_reader()


def test_progress_messages_are_sent(fake_reader):
    msgs = []
    ocr.process_document(_png_bytes(), ".png", progress=msgs.append)
    assert len(msgs) >= 2


# ---------------------------------------------------------------- CSV
def test_csv_contents_and_formula_safety(fake_reader):
    res = ocr.process_document(_png_bytes(), ".png")
    text = ocr.fields_to_csv(res, "=evil.png").decode("utf-8-sig")
    assert "Invoice Number,INV-1024" in text
    assert "Total Amount,$450.00" in text
    assert "'=evil.png" in text          # leading '=' neutralised


def test_preview_for_image_and_pdf():
    assert ocr.render_preview(_png_bytes(), ".png").size == (300, 300)
    assert ocr.render_preview(_pdf_with_text("hello " * 10), ".pdf").width > 100


def test_email_with_dropped_dot_is_repaired():
    assert ocr.extract_fields("Email: billing@abccompanycom")["Email"] == "billing@abccompany.com"
    assert ocr.extract_fields("mail: a.b@mail.co.uk")["Email"] == "a.b@mail.co.uk"
    assert ocr.extract_fields("no address here")["Email"] is None


def test_available_engines_returns_known_names():
    assert set(ocr.available_engines()) <= {"easyocr", "rapidocr"}
