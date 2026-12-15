"""Model Evaluation: metrics, confusion matrix and errors of the saved classifier."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import DOC_CATEGORIES
from modules import document_classifier as dc
from modules import model_evaluation as me
from ui.theme import show_tag
from utils.helpers import get_logger

logger = get_logger("page_evaluation")


def render() -> None:
    st.subheader("📈 Model Evaluation")
    show_tag("local")
    st.caption("Each saved classifier is re-tested live on a held-out test set (documents it never saw while training).")
    t_img, t_txt = st.tabs(["🖼️ Image classifier (fine-tuned YOLO26n-cls)", "📝 Text classifier (scikit-learn)"])
    with t_img:
        _render_image()
    with t_txt:
        _render_text()


def _render_image() -> None:
    from PIL import Image

    from modules import image_classifier as ic

    meta = ic.load_meta()
    if meta is None or not ic.has_model():
        st.info("No fine-tuned image model yet.")
        if st.button("🏋️ Fine-tune the default image model now (5 epochs)", type="primary", key="eval_train_img"):
            with st.spinner("Fine-tuning... (about a minute)"):
                try:
                    ic.train(5, 128, 60, rebuild_dataset=False, save=True)
                except Exception as exc:
                    logger.exception("Image training failed")
                    st.error(f"❌ Training failed: {exc}")
                    return
            st.rerun()
        return
    try:
        with st.spinner("Re-testing the model on the held-out test images..."):
            metrics = ic.evaluate_model(str(ic.IMAGE_MODEL_FILE), meta["imgsz"])
    except Exception as exc:
        logger.exception("Image evaluation failed")
        st.error(f"❌ Evaluation failed: {exc}. Retrain the model on the AI Model Training page.")
        return

    st.markdown(f"**Model:** {meta['base_model']} fine-tuned for {meta['epochs']} epochs at {meta['imgsz']} px · "
                f"trained {meta['trained_at'].replace('T', ' ')} · {metrics['n_samples']} test images")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metrics['accuracy'] * 100:.1f}%")
    c2.metric("Precision (macro)", f"{metrics['precision_macro']:.3f}")
    c3.metric("Recall (macro)", f"{metrics['recall_macro']:.3f}")
    c4.metric("F1-score (macro)", f"{metrics['f1_macro']:.3f}")
    st.warning("⚠️ The images are synthetic, so these scores are optimistic compared with real scanned documents.")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Confusion matrix")
        st.caption("Rows = true type, columns = predicted type.")
        st.plotly_chart(me.confusion_figure(metrics), use_container_width=True, key="cm_img")
    with right:
        st.markdown("#### Per-category scores")
        table = me.per_class_table(metrics)
        st.dataframe(table.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-score": "{:.3f}"}),
                     hide_index=True, use_container_width=True)
        long = table.melt(id_vars="Category", value_vars=["Precision", "Recall", "F1-score"])
        fig = px.bar(long, x="Category", y="value", color="variable", barmode="group", range_y=[0, 1.05],
                     color_discrete_sequence=["#2563EB", "#7C3AED", "#10B981"])
        fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), legend_title_text="")
        st.plotly_chart(fig, use_container_width=True, key="pc_img")

    hist = [h for h in meta["history"] if h.get("val_accuracy") is not None]
    if len(hist) > 1:
        st.markdown("#### Learning curve (validation accuracy per epoch)")
        fig = px.line(pd.DataFrame(hist), x="epoch", y="val_accuracy", markers=True, range_y=[0, 1.02],
                      color_discrete_sequence=["#7C3AED"])
        fig.update_layout(height=240, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True, key="lc_img")

    st.markdown(f"#### Mistakes ({metrics['n_errors']} of {metrics['n_samples']})")
    if metrics["errors"]:
        cols = st.columns(4)
        for i, err in enumerate(metrics["errors"][:8]):
            with cols[i % 4]:
                path = Path(err["text"])
                if path.exists():
                    st.image(Image.open(path), use_container_width=True)
                st.caption(f"True: **{err['true']}**  \nPredicted: **{err['predicted']}**")
    else:
        st.success("No mistakes on the test images.")
    st.download_button("⬇️ Download metrics (JSON)", data=json.dumps(metrics, indent=2).encode("utf-8"),
                       file_name="image_model_metrics.json", mime="application/json", key="dl_img_metrics")


def _render_text() -> None:

    model, meta = dc.load_model(), dc.load_meta()
    if model is None or meta is None:
        st.info("No trained model yet.")
        if st.button("🏋️ Train the default model now", type="primary", key="eval_train_txt"):
            with st.spinner("Training..."):
                try:
                    dc.train_model(dc.DEFAULT_ALGORITHM, save=True)
                except Exception:
                    logger.exception("Training failed")
                    st.error("❌ Training failed. Details were written to results/app.log.")
                    return
            st.rerun()
        return

    try:
        _, test = dc.load_data()
        metrics = me.evaluate(model, list(test["text"]), list(test["label"]), DOC_CATEGORIES)
    except Exception:
        logger.exception("Evaluation failed")
        st.error("❌ Evaluation failed. The saved model or the test data may be damaged. "
                 "Retrain the model on the AI Model Training page.")
        return

    st.markdown(f"**Model:** {meta['algorithm']} · trained {meta['trained_at'].replace('T', ' ')} · "
                f"{metrics['n_samples']} test documents")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metrics['accuracy'] * 100:.1f}%")
    c2.metric("Precision (macro)", f"{metrics['precision_macro']:.3f}")
    c3.metric("Recall (macro)", f"{metrics['recall_macro']:.3f}")
    c4.metric("F1-score (macro)", f"{metrics['f1_macro']:.3f}")
    st.warning("⚠️ The data is synthetic, so these scores are optimistic. Treat them as a demonstration "
               "of the evaluation method, not as real-world accuracy.")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Confusion matrix")
        st.caption("Rows = true type, columns = predicted type. Numbers off the diagonal are mistakes.")
        st.plotly_chart(me.confusion_figure(metrics), use_container_width=True, key="cm_txt")
    with right:
        st.markdown("#### Per-category scores")
        table = me.per_class_table(metrics)
        st.dataframe(table.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-score": "{:.3f}"}),
                     hide_index=True, use_container_width=True)
        long = table.melt(id_vars="Category", value_vars=["Precision", "Recall", "F1-score"])
        fig = px.bar(long, x="Category", y="value", color="variable", barmode="group", range_y=[0, 1.05],
                     color_discrete_sequence=["#2563EB", "#7C3AED", "#10B981"])
        fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), legend_title_text="")
        st.plotly_chart(fig, use_container_width=True, key="pc_txt")

    st.markdown(f"#### Mistakes ({metrics['n_errors']} of {metrics['n_samples']})")
    if metrics["errors"]:
        err = pd.DataFrame(metrics["errors"])
        err["text"] = err["text"].str.slice(0, 160).str.replace("\n", " | ")
        st.dataframe(err.rename(columns={"text": "Text (start)", "true": "True type", "predicted": "Predicted"}),
                     hide_index=True, use_container_width=True)
    else:
        st.success("No mistakes on the test set.")

    with st.expander("What do these metrics mean?"):
        st.markdown(
            "- **Accuracy**: share of all documents classified correctly.\n"
            "- **Precision**: when the model says 'Invoice', how often is it right?\n"
            "- **Recall**: of all real invoices, how many did the model find?\n"
            "- **F1-score**: one number that balances precision and recall.\n"
            "- **Macro average**: the simple average over the four categories.\n"
            "- **Confusion matrix**: shows *which* types get mixed up."
        )
    st.download_button("⬇️ Download metrics (JSON)", data=json.dumps(metrics, indent=2).encode("utf-8"),
                       file_name="model_metrics.json", mime="application/json", key="dl_txt_metrics")
