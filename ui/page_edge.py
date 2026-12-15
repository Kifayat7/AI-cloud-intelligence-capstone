"""Edge AI / HiLens: explanation, architecture and a LOCAL edge-style demo."""
import hashlib
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import IMAGE_EXTENSIONS
from edge import hilens_demo as hd
from modules import vision
from ui.theme import show_tag
from utils.helpers import get_logger, set_metric
from utils.validators import validate_upload

logger = get_logger("page_edge")


def render() -> None:
    st.subheader("📡 Edge AI / HiLens")
    show_tag("sim")
    st.warning("No HiLens device or HiLens service is used in this project. The demo below is a **local simulation** "
               "of edge constraints (one CPU thread, smaller input sizes). Do not describe it as a HiLens deployment.")

    t1, t2, t3, t4, t5, t6 = st.tabs(["What is edge AI?", "Architecture", "Cloud vs Edge", "Huawei HiLens", "Local edge demo", "Export for edge"])

    with t1:
        st.markdown(
            "**Edge AI** means running the AI model *on or near the device that produces the data* (a camera, a "
            "phone, a small computer) instead of sending the data to a distant server.\n\n"
            "**How inference works on an edge device**\n"
            "1. The device captures data (for example a camera frame).\n"
            "2. It pre-processes it (resize, normalise).\n"
            "3. A *pre-trained, optimised* model runs a forward pass and produces a prediction.\n"
            "4. The device acts on the result locally (alert, count, label) and may send only the small result to the cloud.\n\n"
            "**Why it matters:** lower delay, works without a stable network, less bandwidth, and sensitive images "
            "can stay on site. **The trade-off:** limited compute and memory, so models must be small or optimised."
        )
        st.graphviz_chart(hd.EDGE_WORKFLOW_DOT)

    with t2:
        st.markdown("**How HiLens fits into a cloud-to-edge architecture** (simplified, based on Huawei's "
                    "documentation; check the current docs for details):")
        st.graphviz_chart(hd.HILENS_ARCH_DOT)
        st.caption("Dashed arrows are the flow of status and results. This diagram is an illustration, "
                   "not something this project has deployed.")

    with t3:
        st.dataframe(pd.DataFrame(hd.COMPARISON, columns=["Aspect", "Cloud AI", "Edge AI"]),
                     hide_index=True, use_container_width=True)
        st.caption("General comparison. Real numbers depend on the model, network and hardware.")

    with t4:
        show_tag("int")
        for fact in hd.HILENS_FACTS:
            st.markdown(f"- {fact}")
        st.markdown(
            "**Not done in this project:** registering a device, creating a skill, converting a model for an edge "
            "chip, or deploying to HiLens. These need a supported device and a Huawei Cloud account. See "
            "Huawei Cloud's HiLens documentation for the exact steps."
        )

    with t5:
        _local_demo()
    with t6:
        _export_tab()


def _local_demo() -> None:
    if True:
        st.markdown("Run your pretrained YOLO26 models at smaller input sizes on a single CPU thread and watch how "
                    "speed and results change. This is what engineers tune when fitting a model onto a small device.")
        kind = st.radio("Model to test", ["Classifier (YOLO26n-cls)", "Object detector (YOLO26n)"], horizontal=True)
        uploaded = st.file_uploader("Upload an image for the demo (JPG or PNG)",
                                    type=sorted(e.lstrip(".") for e in IMAGE_EXTENSIONS), key="edge_upload")
        runs = st.slider("Timing runs per size", 2, 10, 3)
        single = st.checkbox("Limit to 1 CPU thread (simulates a weak edge device)", value=True)
        if uploaded is None:
            st.info("Upload an image to run the demo.")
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
        st.image(img, width=240)
        if st.button("▶️ Run local edge demo", type="primary"):
            with st.spinner("Loading the model and timing inference..."):
                try:
                    if kind.startswith("Classifier"):
                        result = hd.benchmark_resolutions(vision.load_classifier(), img, runs=runs, single_thread=single)
                    else:
                        result = hd.benchmark_detector(vision.load_detector(), img, runs=runs, single_thread=single)
                except (vision.VisionDependencyError, vision.VisionError) as exc:
                    st.error(f"❌ {exc}")
                    return
                except Exception:
                    logger.exception("Edge demo failed")
                    st.error("❌ The demo failed. Details were written to results/app.log.")
                    return
            st.session_state["edge_result"] = {"key": hashlib.sha256(data).hexdigest()[:12], "result": result}
            set_metric("edge_demo", {"model": result["model"].split(" (")[0], "latency_ms": result["rows"][0]["Avg latency (ms)"]})

        saved = st.session_state.get("edge_result")
        if saved:
            res = saved["result"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Model", res["model"].split(" (")[0])
            c2.metric("Parameters", f"{res['params_millions']} M")
            c3.metric("Weight file size", f"{res['size_mb_fp32']} MB")
            df = pd.DataFrame(res["rows"])
            st.dataframe(df, hide_index=True, use_container_width=True)
            fig = px.bar(df, x="Input size", y="Avg latency (ms)", color_discrete_sequence=["#06B6D4"])
            fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"Measured on this computer with {res['threads']} thread(s), {res['runs']} runs per size. "
                       "Absolute times will differ on a real edge device.")


def _export_tab() -> None:
    from edge import export as ex

    st.markdown("An edge device usually runs a model through a lightweight runtime, not full PyTorch. **ONNX** is a "
                "common portable format. Export one of your models, then compare it with the original on the same image.")
    show_tag("local")
    st.caption("This produces a real ONNX file you can download. It does **not** deploy anything to a HiLens device: "
               "preparing a model for HiLens uses Huawei's own tools and console.")
    sources = ex.available_sources()
    name = st.selectbox("Model to export", list(sources))
    size_default = sources[name]["imgsz"]
    size = st.select_slider("Input size (pixels)", options=[160, 224, 320, 416, 640], value=size_default or 224) \
        if sources[name]["key"] != "finetuned" else None
    uploaded = st.file_uploader("Image to benchmark with (JPG or PNG)", type=sorted(e.lstrip(".") for e in IMAGE_EXTENSIONS),
                                key="export_upload")
    if st.button("📦 Export to ONNX and compare", type="primary", disabled=uploaded is None):
        data = uploaded.getvalue()
        check = validate_upload(uploaded.name, data, allowed=IMAGE_EXTENSIONS)
        if not check.ok:
            st.error(f"❌ {check.message}")
            return
        try:
            img = vision.open_image(data)
            with st.spinner("Exporting and benchmarking..."):
                export = ex.export_onnx(name, size)
                comparison = ex.compare_runtimes(export, img)
        except (ex.EdgeExportError, vision.VisionError) as exc:
            st.error(f"❌ {exc}")
            return
        except Exception:
            logger.exception("Export failed")
            st.error("❌ Export failed. Details were written to results/app.log.")
            return
        st.session_state["edge_export"] = {"export": export, "comparison": comparison}
        set_metric("edge_demo", {"model": name.split(" (")[0], "latency_ms": comparison["rows"][1]["Avg latency (ms)"]})
    if uploaded is None:
        st.info("Upload an image to benchmark with.")

    saved = st.session_state.get("edge_export")
    if saved:
        export, comp = saved["export"], saved["comparison"]
        st.success(f"✅ Exported **{export['source']}** to ONNX in {export['seconds']} s ({export['size_mb']} MB, "
                   f"input {export['imgsz']}x{export['imgsz']}).")
        st.dataframe(pd.DataFrame(comp["rows"]), hide_index=True, use_container_width=True)
        if comp["speedup"]:
            st.metric("ONNX speed vs PyTorch", f"{comp['speedup']}x")
        st.caption(("Both runtimes gave the same result. " if comp["same_result"] else
                    "The two runtimes gave slightly different results (small numeric differences are normal). ") +
                   f"Latency is the average of {comp['runs']} runs on this computer with default CPU threads.")
        with open(export["onnx_path"], "rb") as f:
            st.download_button("⬇️ Download the .onnx file", data=f.read(),
                               file_name=Path(export["onnx_path"]).name, mime="application/octet-stream")
