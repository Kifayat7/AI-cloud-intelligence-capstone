"""Image Recognition: classify (YOLO26n-cls) or detect objects (YOLO26n)."""
import hashlib
import io
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import IMAGE_EXTENSIONS, MAX_FILE_SIZE_MB
from modules import vision
from ui.theme import show_tag
from utils.file_handler import safe_stem
from utils.helpers import get_logger, record_operation
from utils.validators import validate_upload

logger = get_logger("page_vision")


def _run(label: str, work):
    """Run `work()` with friendly error handling. Returns the result or None."""
    with st.status(label, expanded=True) as status:
        try:
            st.write("⏳ Loading the model (first use may download weights if the file is missing)...")
            result = work()
        except vision.VisionDependencyError as exc:
            status.update(label="Missing software", state="error")
            st.error(f"❌ {exc}")
        except vision.VisionError as exc:
            status.update(label="Failed", state="error")
            st.error(f"❌ {exc}")
        except Exception:
            logger.exception("Vision failure")
            status.update(label="Failed", state="error")
            st.error("❌ Unexpected error. Details were written to results/app.log.")
        else:
            status.update(label="Done", state="complete", expanded=False)
            return result
    return None


def render() -> None:
    st.subheader("🖼️ Image Recognition (Computer Vision)")
    show_tag("local")
    st.caption("Two pretrained YOLO26 models run on this computer: one **names what the whole picture shows** "
               "(1,000 ImageNet classes) and one **finds and boxes objects** (80 COCO classes such as person, car, "
               "laptop, cup). They cannot read text and do not know objects outside those lists.")
    with st.expander("Pretrained model files used in this project"):
        st.dataframe(pd.DataFrame(vision.model_inventory()), hide_index=True, use_container_width=True)
        st.caption("Ultralytics YOLO is licensed under AGPL-3.0. See the README before you publish or deploy.")

    mode = st.radio("What do you want to do?", ["🏷️ Classify the image", "📦 Detect objects (boxes)"],
                    horizontal=True)
    detect_mode = mode.startswith("📦")

    types = sorted(e.lstrip(".") for e in IMAGE_EXTENSIONS)
    uploaded = st.file_uploader(f"Upload an image (JPG or PNG, max {MAX_FILE_SIZE_MB} MB)", type=types)
    if uploaded is None:
        st.info("Upload a photo of everyday objects (people, vehicles, a laptop, a dog, a cup) to test the models.")
        return

    data = uploaded.getvalue()
    check = validate_upload(uploaded.name, data, allowed=IMAGE_EXTENSIONS)
    if not check.ok:
        st.error(f"❌ {check.message}")
        return
    try:
        img = vision.open_image(data)
    except vision.VisionError as exc:
        st.error(f"❌ {exc}")
        return
    digest = hashlib.sha256(data).hexdigest()[:16]

    if not detect_mode:
        _classify_ui(img, uploaded.name, f"cls:{uploaded.name}:{digest}")
    else:
        _detect_ui(img, uploaded.name, f"det:{uploaded.name}:{digest}")


def _classify_ui(img, name, key):
    left, right = st.columns([1, 1.3])
    with left:
        st.image(img, caption=name, use_container_width=True)
    with right:
        top_k = st.slider("Number of predictions to show", 1, 10, 5)
        if st.button("🔍 Identify Image", type="primary", use_container_width=True):
            result = _run("Classifying...", lambda: vision.predict(img, vision.load_classifier(), top_k=top_k))
            if result:
                st.session_state["vision_state"] = {"key": key, "result": result, "name": name}
                st.session_state["last_image"] = {"file": name, "predictions": result["predictions"]}
                record_operation("images_recognized")
                st.toast("Image recognised. Dashboard counter updated.", icon="✅")

    state = st.session_state.get("vision_state")
    if not state or state["key"] != key:
        return
    result = state["result"]
    preds = result["predictions"]
    top = preds[0]
    st.success(f"✅ Top prediction: **{top['label']}** ({top['confidence'] * 100:.1f}%)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Top label", top["label"])
    c2.metric("Confidence", f"{top['confidence'] * 100:.1f}%")
    c3.metric("Inference time", f"{result['latency_ms']:.0f} ms")
    group = vision.broad_category(top["label"])
    if group:
        st.caption(f"Broad category (simple keyword rule, not a model output): **{group}**")
    if top["confidence"] < 0.3:
        st.warning("The model is not confident. The picture may not match one of its 1,000 classes.")
    df = pd.DataFrame(preds)
    fig = px.bar(df, x="confidence", y="label", orientation="h", range_x=[0, 1], color_discrete_sequence=["#10B981"])
    fig.update_layout(yaxis_autorange="reversed", height=60 + 40 * len(df), margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(df.rename(columns={"rank": "Rank", "label": "Label", "confidence": "Confidence"}),
                 hide_index=True, use_container_width=True)
    _downloads(result, name)


def _detect_ui(img, name, key):
    left, right = st.columns([1, 1.3])
    with left:
        st.image(img, caption=name, use_container_width=True)
    with right:
        conf = st.slider("Minimum confidence", 0.05, 0.90, 0.25, 0.05,
                         help="Lower finds more objects but adds more mistakes.")
        size = st.select_slider("Detection size (pixels)", options=[320, 480, 640], value=640,
                                help="Smaller is faster but can miss small objects.")
        if st.button("📦 Detect Objects", type="primary", use_container_width=True):
            result = _run("Detecting objects...", lambda: vision.run_detection(img, vision.load_detector(), conf, size))
            if result:
                st.session_state["vision_state"] = {"key": key, "result": result, "name": name, "image": img}
                st.session_state["last_image"] = {"file": name, "predictions": [
                    {"label": d["label"], "confidence": d["confidence"]} for d in result["detections"][:5]]}
                record_operation("images_recognized")
                st.toast("Objects detected. Dashboard counter updated.", icon="✅")

    state = st.session_state.get("vision_state")
    if not state or state["key"] != key or state["result"].get("mode") != "detect":
        return
    result = state["result"]
    dets = result["detections"]
    annotated = vision.draw_boxes(img, dets)
    if dets:
        summary = ", ".join(f"{n} {lbl}" for lbl, n in sorted(result["counts"].items(), key=lambda x: -x[1]))
        st.success(f"✅ Found {len(dets)} object(s): {summary}")
    else:
        st.warning("No objects found at this confidence. Try lowering the minimum confidence.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Objects found", len(dets))
    c2.metric("Different types", len(result["counts"]))
    c3.metric("Inference time", f"{result['latency_ms']:.0f} ms")
    st.image(annotated, caption="Detected objects", use_container_width=True)
    if dets:
        df = pd.DataFrame(dets)
        df["box"] = df["box"].astype(str)
        st.dataframe(df.rename(columns={"label": "Object", "confidence": "Confidence", "box": "Box (x1, y1, x2, y2)"}),
                     hide_index=True, use_container_width=True)
        counts = pd.DataFrame({"Object": list(result["counts"]), "Count": list(result["counts"].values())})
        fig = px.bar(counts, x="Object", y="Count", color_discrete_sequence=["#7C3AED"])
        fig.update_layout(height=240, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)
    buf = io.BytesIO()
    annotated.save(buf, "PNG")
    _downloads(result, name, annotated_png=buf.getvalue())


def _downloads(result, name, annotated_png=None):
    stem = safe_stem(name)
    cols = st.columns([1, 1, 1, 1] if annotated_png else [1, 1, 2])
    cols[0].download_button("⬇️ Download JSON", data=json.dumps(result, indent=2).encode("utf-8"),
                            file_name=f"{stem}_vision.json", mime="application/json", use_container_width=True)
    cols[1].download_button("⬇️ Download CSV", data=vision.results_to_csv(result, name),
                            file_name=f"{stem}_vision.csv", mime="text/csv", use_container_width=True)
    if annotated_png:
        cols[2].download_button("⬇️ Annotated image", data=annotated_png, file_name=f"{stem}_detected.png",
                                mime="image/png", use_container_width=True)
