"""AutoML Experiments: compare several algorithms locally."""
import pandas as pd
import plotly.express as px
import streamlit as st

from modules import automl
from modules import document_classifier as dc
from ui.theme import show_tag
from utils.helpers import get_logger, set_metric

logger = get_logger("page_automl")


PRESETS = {
    "Quick (2 epochs, 64 px)": {"epochs": 2, "imgsz": 64},
    "Balanced (4 epochs, 96 px)": {"epochs": 4, "imgsz": 96},
    "Thorough (6 epochs, 128 px)": {"epochs": 6, "imgsz": 128},
}


def render() -> None:
    st.subheader("🧪 AutoML Experiments")
    show_tag("local")
    st.caption("Try several options on the same data, compare them with the same metrics and keep the best. "
               "These are local experiments. They are **not** Huawei ModelArts AutoML runs.")
    t_img, t_txt = st.tabs(["🖼️ Image classifier: fine-tuning settings", "📝 Text classifier: algorithms"])
    with t_img:
        _render_image()
    with t_txt:
        _render_text()


def _render_image() -> None:
    from modules import image_classifier as ic
    from modules import vision

    st.markdown("Fine-tune your pretrained **yolo26n-cls** with different settings (how long, and at what image size) "
                "and see which gives the best result for the time spent.")
    chosen = st.multiselect("Settings to compare", list(PRESETS), default=list(PRESETS)[:2])
    per_class = st.slider("Training images per class", 20, 100, 40, key="auto_per_class",
                          help="Fewer images makes every run faster.")
    total_epochs = sum(PRESETS[c]["epochs"] for c in chosen)
    st.caption(f"Total of {total_epochs} training epochs. On a modest CPU this takes roughly a minute or two.")
    if st.button("🚀 Run Image Experiments", type="primary", disabled=not chosen, key="run_img_auto"):
        log = st.empty()
        try:
            with st.spinner("Running experiments..."):
                result = ic.run_experiments([{"name": c, **PRESETS[c]} for c in chosen], per_class,
                                            progress=lambda m: log.write(f"⏳ {m}"))
        except (ic.ImageModelError, vision.VisionError) as exc:
            log.empty()
            st.error(f"❌ {exc}")
        except Exception:
            log.empty()
            logger.exception("Image AutoML failed")
            st.error("❌ The experiments failed. Details were written to results/app.log.")
        else:
            log.empty()
            st.session_state["automl_img_result"] = result
            best = next(r for r in result["rows"] if r["Configuration"] == result["best"])
            set_metric("automl_best", {"algorithm": f"YOLO26n-cls fine-tune: {result['best']}",
                                       "f1": best["F1-score"], "time": best["Training time (s)"]})
            st.toast("Experiments finished.", icon="✅")

    result = st.session_state.get("automl_img_result")
    if not result:
        st.info("Choose settings and click **Run Image Experiments**.")
        return
    df = pd.DataFrame(result["rows"])
    st.success(f"✅ Best by F1-score: **{result['best']}**")
    st.dataframe(df, hide_index=True, use_container_width=True)
    left, right = st.columns(2)
    with left:
        long = df.melt(id_vars="Configuration", value_vars=["Accuracy", "Precision", "Recall", "F1-score"])
        fig = px.bar(long, x="Configuration", y="value", color="variable", barmode="group", range_y=[0, 1.05],
                     color_discrete_sequence=["#2563EB", "#7C3AED", "#10B981", "#0B1B3A"])
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), legend_title_text="")
        st.plotly_chart(fig, use_container_width=True, key="auto_img_q")
    with right:
        fig = px.bar(df, x="Configuration", y="Training time (s)", color="Configuration",
                     color_discrete_sequence=["#2563EB", "#7C3AED", "#10B981"])
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
        st.plotly_chart(fig, use_container_width=True, key="auto_img_t")
    st.caption("Synthetic images, so scores are close together and optimistic. Timing depends on your computer.")
    pick = st.selectbox("Make this the active image model", [r["Configuration"] for r in result["rows"]],
                        index=[r["Configuration"] for r in result["rows"]].index(result["best"]), key="auto_img_pick")
    if st.button("✅ Set as active image model", key="auto_img_activate"):
        try:
            ic.activate_experiment(result, pick)
            st.success(f"'{pick}' is now the active image model (see Model Evaluation).")
        except Exception:
            logger.exception("Could not activate")
            st.error("❌ Could not save the model. Details were written to results/app.log.")


def _render_text() -> None:
    st.markdown("Compare four scikit-learn algorithms on the document **text**.")

    algos = st.multiselect("Algorithms to compare", list(dc.ALGORITHMS), default=list(dc.ALGORITHMS))
    c1, c2 = st.columns(2)
    folds = c1.select_slider("Cross-validation folds", options=[3, 5], value=3,
                             help="Cross-validation repeats the training on different slices of the training data "
                                  "to check the score is stable.")
    tune = c2.checkbox("Also search for better settings (slower)", value=False,
                       help="Tries a few values of the main setting of each algorithm.")

    if st.button("🚀 Run Experiments", type="primary", disabled=not algos, key="run_txt_auto"):
        log = st.empty()
        try:
            with st.spinner("Running experiments..."):
                result = automl.run_experiments(algos, cv_folds=folds, tune=tune,
                                                progress=lambda m: log.write(f"⏳ {m}"))
        except Exception:
            logger.exception("AutoML failed")
            log.empty()
            st.error("❌ The experiments failed. Details were written to results/app.log.")
        else:
            log.empty()
            st.session_state["automl_result"] = result
            best_row = next(r for r in result["rows"] if r["Algorithm"] == result["best"])
            set_metric("automl_best", {"algorithm": result["best"], "f1": best_row["F1-score"],
                                       "time": best_row["Training time (s)"]})
            st.toast("Experiments finished.", icon="✅")

    result = st.session_state.get("automl_result")
    if not result:
        st.info("Choose algorithms and click **Run Experiments**. It takes a few seconds.")
    else:
        df = pd.DataFrame(result["rows"])
        st.success(f"✅ Best by F1-score: **{result['best']}**  "
                   f"(trained on {result['n_train']} documents, tested on {result['n_test']})")
        show_cols = [c for c in df.columns if not (c == "Search time (s)" and not result["tuned"])]
        if not result["tuned"]:
            show_cols = [c for c in show_cols if c != "Best settings"]
        st.dataframe(df[show_cols], hide_index=True, use_container_width=True)
        st.caption("Scores come from synthetic data and are close together. On real data the differences are "
                   "usually larger. Training time depends on your computer.")

        left, right = st.columns(2)
        with left:
            st.markdown("#### Quality metrics")
            long = df.melt(id_vars="Algorithm", value_vars=["Accuracy", "Precision", "Recall", "F1-score"])
            fig = px.bar(long, x="Algorithm", y="value", color="variable", barmode="group",
                         range_y=[max(0.0, df[["Accuracy", "F1-score"]].min().min() - 0.05), 1.0],
                         color_discrete_sequence=["#2563EB", "#7C3AED", "#10B981", "#0B1B3A"])
            fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), legend_title_text="")
            st.plotly_chart(fig, use_container_width=True, key="auto_txt_q")
        with right:
            st.markdown("#### Training time (seconds)")
            fig = px.bar(df, x="Algorithm", y="Training time (s)", color="Algorithm",
                         color_discrete_sequence=["#2563EB", "#7C3AED", "#10B981", "#0B1B3A"])
            fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
            st.plotly_chart(fig, use_container_width=True, key="auto_txt_t")

        st.markdown("#### Use one of these models")
        pick = st.selectbox("Make this the active document classifier", [r["Algorithm"] for r in result["rows"]],
                            index=[r["Algorithm"] for r in result["rows"]].index(result["best"]))
        if st.button("✅ Set as active model", key="txt_activate"):
            try:
                automl.activate(result, pick)
                st.success(f"{pick} is now the active model (used by Document Analysis and Model Evaluation).")
            except Exception:
                logger.exception("Could not save model")
                st.error("❌ Could not save the model. Details were written to results/app.log.")

    with st.expander("How does this relate to Huawei ModelArts AutoML / ExeML?", expanded=False):
        st.markdown(
            "**Idea in common:** try several models and settings, compare them with the same metrics, keep the best.\n\n"
            "**What ModelArts adds:** Huawei's managed automated-learning features run this search in the cloud, "
            "with managed compute, data management and one-click deployment. Which data types and algorithms are "
            "supported changes over time, so check the current ModelArts documentation.\n\n"
            "**What this page is:** a transparent, manual comparison of four scikit-learn algorithms on your computer. "
            "It does not call ModelArts, and its results must never be described as a ModelArts AutoML execution."
        )
