"""Document Analysis: upload, OCR, field extraction, document classification, downloads."""
import hashlib

import pandas as pd
import streamlit as st

from config.settings import ALLOWED_EXTENSIONS, MAX_FILE_SIZE_MB, OCR_DETAIL_LEVELS, OCR_ENGINE
from modules import document_classifier as dc
from modules import ocr
from ui.theme import show_tag
from utils.file_handler import safe_stem
from utils.helpers import bump_category, get_logger, record_operation
from utils.validators import validate_upload

logger = get_logger("page_document")


def _classify(text: str):
    """Document type from the trained ML model. Never blocks the OCR result if it fails."""
    try:
        return dc.classify_document(text)
    except Exception:
        logger.exception("Document classification failed")
        return None


def render() -> None:
    st.subheader("📄 Document Analysis (OCR)")
    show_tag("local")
    st.caption(f"Upload a PDF, JPG, JPEG or PNG (max {MAX_FILE_SIZE_MB} MB). Files are processed in memory "
               "and are not saved to disk. No cloud OCR service is used.")

    engines = ocr.available_engines()
    engine, canvas = None, None
    labels = {"easyocr": "EasyOCR (CRAFT text detector)", "rapidocr": "RapidOCR (faster, lightweight)"}
    if OCR_ENGINE in engines:          # the OCR_ENGINE setting decides which engine is pre-selected
        engines = [OCR_ENGINE] + [e for e in engines if e != OCR_ENGINE]
    if engines:
        c_a, c_b = st.columns(2)
        engine = c_a.selectbox("OCR engine", engines, format_func=lambda e: labels[e], index=0,
                               help="EasyOCR uses the CRAFT model from models/pretrained/. RapidOCR is a lighter alternative.")
        if engine == "easyocr":
            level = c_b.selectbox("Detail level", list(OCR_DETAIL_LEVELS), index=1,
                                  help="Smaller is faster. Larger can read smaller text but is slower.")
            canvas = OCR_DETAIL_LEVELS[level]
            st.caption("ℹ️ EasyOCR with the CRAFT model needs roughly 1.2 to 2 GB of memory (measured) and is slower on "
                       "weak CPUs. On low-memory hosting choose **RapidOCR** (about 0.45 GB).")

    types = sorted(e.lstrip(".") for e in ALLOWED_EXTENSIONS)
    uploaded = st.file_uploader("Upload a document", type=types, label_visibility="collapsed")
    if uploaded is None:
        st.info("Choose a file to begin. Tip: try `assets/sample_invoice.png` from the project folder.")
        return

    data = uploaded.getvalue()
    check = validate_upload(uploaded.name, data)
    if not check.ok:
        st.error(f"❌ {check.message}")
        return
    file_key = f"{uploaded.name}:{hashlib.sha256(data).hexdigest()[:16]}"

    left, right = st.columns([1, 1.3])
    with left:
        st.markdown("**Preview**")
        try:
            st.image(ocr.render_preview(data, check.extension), use_container_width=True,
                     caption=f"{uploaded.name} ({len(data) / 1024:.0f} KB)")
        except ocr.OCRError as exc:
            st.warning(f"Preview unavailable: {exc}")
        except Exception:
            logger.exception("Preview failed")
            st.warning("Preview unavailable for this file.")

    with right:
        st.markdown("**Processing**")
        if st.button("🚀 Process Document", type="primary", use_container_width=True):
            st.session_state.pop("ocr_state", None)
            with st.status("Processing document...", expanded=True) as status:
                try:
                    result = ocr.process_document(data, check.extension,
                                                  progress=lambda msg: st.write(f"⏳ {msg}"),
                                                  engine=engine, canvas_size=canvas)
                except ocr.OCRDependencyError as exc:
                    status.update(label="Missing software", state="error")
                    st.error(f"❌ {exc}")
                except ocr.OCRError as exc:
                    status.update(label="Processing failed", state="error")
                    st.error(f"❌ {exc}")
                except Exception:
                    logger.exception("Unexpected OCR failure")
                    status.update(label="Processing failed", state="error")
                    st.error("❌ Unexpected error while processing. Details were written to results/app.log.")
                else:
                    if not result.text:
                        status.update(label="No text found", state="error")
                        st.warning("⚠️ No readable text was found. Try a sharper, higher-resolution image.")
                    else:
                        st.write("⏳ Classifying the document type...")
                        category = _classify(result.text)
                        status.update(label="Processing complete", state="complete", expanded=False)
                        st.session_state["ocr_state"] = {"key": file_key, "result": result,
                                                         "name": uploaded.name, "category": category}
                        st.session_state["extracted_text"] = result.text  # reused by other pages
                        st.session_state["last_document"] = {"file": uploaded.name, "fields": result.fields,
                                                             "engine": result.engine}
                        record_operation("documents_processed")
                        if category:
                            bump_category(category["category"])
                        st.toast("Document processed. Dashboard counter updated.", icon="✅")
        elif st.session_state.get("ocr_state", {}).get("key") != file_key:
            st.caption("Click **Process Document** to extract text. The first run may take longer while "
                       "the OCR engine loads.")

    state = st.session_state.get("ocr_state")
    if not state or state["key"] != file_key:
        return
    result: ocr.OCRResult = state["result"]

    st.success("✅ Document processed successfully.")
    for note in result.notes:
        st.warning(note)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Pages processed", len(result.pages))
    c2.metric("Characters", len(result.text))
    c3.metric("OCR confidence", f"{result.avg_confidence * 100:.0f}%" if result.avg_confidence is not None else "n/a")
    c4.metric("Time", f"{result.seconds:.1f}s")
    cat = state.get("category")
    c5.metric("Document type", cat["category"] if cat else "n/a",
              f"{cat['confidence'] * 100:.0f}% confidence" if cat else None, delta_color="off")
    st.caption(f"OCR engine: **{result.engine}**. Document type comes from the scikit-learn classifier "
               "trained on the AI Model Training page.")
    if result.avg_confidence is not None and result.avg_confidence < 0.5:
        st.warning("OCR confidence is low. The text may contain mistakes; check it carefully.")
    if cat and cat["confidence"] < 0.6:
        st.warning("The document type is uncertain. The classifier was trained on synthetic documents.")

    st.markdown("#### Extracted fields")
    st.caption("Rule-based and best effort. Always check the values against the document.")
    st.dataframe(pd.DataFrame([{"Field": k, "Value": v or "Not found"} for k, v in result.fields.items()]),
                 hide_index=True, use_container_width=True)

    st.markdown("#### Extracted text")
    st.text_area("Extracted text", value=result.text, height=300, label_visibility="collapsed",
                 key=f"text_{file_key}")

    stem = safe_stem(state["name"])
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("⬇️ Download Extracted Text", data=result.text.encode("utf-8"),
                       file_name=f"{stem}_extracted.txt", mime="text/plain", use_container_width=True)
    d2.download_button("⬇️ Download CSV", data=ocr.fields_to_csv(result, state["name"]),
                       file_name=f"{stem}_fields.csv", mime="text/csv", use_container_width=True)
    st.info("➡️ Open **Text Intelligence** to analyse this text (use the 'Load OCR text' button there).")

    with st.expander("Per-page details"):
        st.dataframe(pd.DataFrame(result.pages), hide_index=True, use_container_width=True)
