"""AI Model Training: train the document classifier (scikit-learn, local)."""
import pandas as pd
import plotly.express as px
import streamlit as st

from modules import document_classifier as dc
from ui.theme import show_tag
from utils.helpers import bump_category, get_logger

logger = get_logger("page_training")


def _use_ocr_text() -> None:
    st.session_state["clf_input"] = st.session_state.get("extracted_text", "")[:5000]


def render() -> None:
    st.subheader("🏋️ AI Model Training")
    show_tag("local")
    st.caption("Teach the app to recognise four document types (Invoice, Resume, Receipt, Application Form). "
               "This is the workflow that Huawei ModelArts automates in the cloud, run locally for $0.")
    t_img, t_txt = st.tabs(["🖼️ Image classifier (fine-tune your pretrained YOLO26n-cls)", "📝 Text classifier (scikit-learn)"])
    with t_img:
        _render_image()
    with t_txt:
        _render_text()


def _render_image() -> None:
    from PIL import Image

    from modules import image_classifier as ic
    from modules import vision

    st.markdown(
        "**Transfer learning:** your pretrained `yolo26n-cls.pt` already understands general visual shapes. "
        "Here it is **fine-tuned** (adapted) to recognise the four document types from a picture of the page. "
        "This is much faster than training from scratch and needs far less data."
    )
    st.warning("⚠️ The page images are **synthetic** (drawn by the app in four layouts, with noise and some deliberately "
               "ambiguous pages). Scores will be higher than on real scans.")

    # ---- dataset ----------------------------------------------------------------
    st.markdown("#### 1. Dataset")
    summary = ic.dataset_summary()
    if summary["counts"]:
        cols = st.columns(len(summary["counts"]))
        for col, (split, counts) in zip(cols, summary["counts"].items()):
            col.metric(f"{split.title()} images", sum(counts.values()))
        samples = [(c, next(iter(sorted((ic.idd.IMAGE_DIR / "train" / c).glob("*.png"))), None))
                   for c in ic.idd.class_folders()]
        cols = st.columns(4)
        for col, (c, path) in zip(cols, samples):
            if path:
                col.image(Image.open(path), caption=c.replace("_", " "), use_container_width=True)
    else:
        st.info("The image dataset will be generated automatically when you start training (about half a minute).")

    # ---- training ---------------------------------------------------------------
    st.markdown("#### 2. Fine-tune")
    c1, c2, c3 = st.columns(3)
    epochs = c1.slider("Epochs", 1, ic.MAX_EPOCHS, 5, help="One epoch = one pass over all training images.")
    imgsz = c2.select_slider("Image size (pixels)", options=[64, 96, 128, 160], value=128,
                             help="Larger sees more detail but is slower.")
    per_class = c3.slider("Training images per class", 20, ic.MAX_PER_CLASS, 60)
    rebuild = st.checkbox("Generate a fresh dataset", value=not summary["counts"],
                          help="Needed if you changed the number of images per class.")
    if st.button("🏋️ Fine-tune the Model", type="primary", key="train_img"):
        bar = st.progress(0.0, text="Preparing the dataset and loading the pretrained model...")

        def on_epoch(epoch, total, row):
            acc = row.get("val_accuracy")
            bar.progress(epoch / total, text=f"Epoch {epoch}/{total}" + (f": validation accuracy {acc:.1%}" if acc is not None else ""))

        try:
            meta = ic.train(epochs, imgsz, per_class, rebuild_dataset=rebuild, save=True, progress=on_epoch)
        except (ic.ImageModelError, vision.VisionError) as exc:
            bar.empty()
            st.error(f"❌ {exc}")
        except Exception:
            bar.empty()
            logger.exception("Image training failed")
            st.error("❌ Training failed. Details were written to results/app.log.")
        else:
            bar.progress(1.0, text="Done")
            st.success(f"✅ Fine-tuned in {meta['train_seconds']:.0f}s. Test accuracy: "
                       f"{meta['metrics']['accuracy'] * 100:.1f}%. The model is saved and active.")
            st.toast("Image model trained and saved.", icon="✅")

    meta = ic.load_meta()
    if meta:
        mt = meta["metrics"]
        st.markdown("**Current saved image model**")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test accuracy", f"{mt['accuracy'] * 100:.1f}%")
        m2.metric("Epochs / size", f"{meta['epochs']} / {meta['imgsz']}px")
        m3.metric("Training time", f"{meta['train_seconds']:.0f}s")
        m4.metric("Parameters", f"{meta['params'] / 1e6:.2f} M")
        hist = [h for h in meta["history"] if h.get("val_accuracy") is not None]
        if len(hist) > 1:
            df = pd.DataFrame(hist)
            fig = px.line(df, x="epoch", y="val_accuracy", markers=True, range_y=[0, 1.02],
                          color_discrete_sequence=["#7C3AED"], labels={"val_accuracy": "Validation accuracy"})
            fig.update_layout(height=240, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, use_container_width=True)
        st.caption("Open **Model Evaluation** for the confusion matrix and mistakes.")

    # ---- try it -----------------------------------------------------------------
    st.markdown("#### 3. Try it on a page image")
    up = st.file_uploader("Upload a picture of a document page (JPG or PNG)", type=["png", "jpg", "jpeg"], key="img_try")
    if up is not None:
        from config.settings import IMAGE_EXTENSIONS
        from utils.validators import validate_upload
        data = up.getvalue()
        check = validate_upload(up.name, data, allowed=IMAGE_EXTENSIONS)
        if not check.ok:
            st.error(f"❌ {check.message}")
        else:
            try:
                img = vision.open_image(data)
                st.image(img, width=260)
                if st.button("🔎 Classify this page", key="classify_img"):
                    res = ic.classify_image(img)
                    st.success(f"Predicted type: **{res['category']}** ({res['confidence'] * 100:.0f}% confidence)")
                    if res["confidence"] < 0.6:
                        st.warning("Low confidence: the picture may not look like any of the four trained types.")
                    df = pd.DataFrame({"Category": list(res["probabilities"]), "Probability": list(res["probabilities"].values())})
                    fig = px.bar(df, x="Probability", y="Category", orientation="h", range_x=[0, 1],
                                 color_discrete_sequence=["#7C3AED"])
                    fig.update_layout(yaxis_autorange="reversed", height=230, margin=dict(l=0, r=0, t=10, b=0))
                    st.plotly_chart(fig, use_container_width=True)
            except (ic.ImageModelError, vision.VisionError) as exc:
                st.error(f"❌ {exc}")
            except Exception:
                logger.exception("Image classification failed")
                st.error("❌ Classification failed. Details were written to results/app.log.")

    with st.expander("Use your own labelled images"):
        st.markdown(
            "Put your images in `dataset/images/` using this layout, then untick **Generate a fresh dataset**:\n\n"
            "```\ndataset/images/train/Invoice/*.png   (and Receipt, Resume, Application_Form)\n"
            "dataset/images/val/<same class folders>/\ndataset/images/test/<same class folders>/\n```\n"
            "Folder names must match the four classes. Use real documents only if you are allowed to."
        )


def _render_text() -> None:
    st.caption("Classic machine learning on the document's **text** with scikit-learn (TF-IDF + a classifier).")

    with st.expander("How the training works (read this first)", expanded=False):
        st.markdown(
            "1. **Dataset**: labelled example documents (`dataset/train/train.csv`, `dataset/test/test.csv`).\n"
            "2. **Pre-processing**: lower-case, replace numbers and emails with tokens, remove punctuation.\n"
            "3. **TF-IDF**: turns each text into numbers by weighting words that are frequent in a document but rare overall.\n"
            "4. **Train**: an algorithm learns which words point to which document type.\n"
            "5. **Evaluate** on documents it has *never seen* (the test set).\n"
            "6. **Save** the model so the app can reuse it."
        )

    # ---- dataset --------------------------------------------------------------
    st.markdown("#### 1. Dataset")
    try:
        info = dc.dataset_summary()
    except Exception:
        logger.exception("Dataset could not be loaded")
        st.error("❌ The dataset could not be loaded. Check `dataset/train/train.csv` and `dataset/test/test.csv`.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Training documents", info["train_rows"])
    c2.metric("Test documents", info["test_rows"])
    c3.metric("Average length", f"{info['avg_chars']} characters")
    st.warning("⚠️ This dataset is **synthetic** (generated by `modules/dataset_builder.py`). It includes overlap, "
               "missing lines and OCR-style typos, but scores on real scanned documents would usually be lower.")
    counts = pd.DataFrame({"Category": list(info["train_counts"]), "Documents": list(info["train_counts"].values())})
    fig = px.bar(counts, x="Category", y="Documents", color="Category",
                 color_discrete_sequence=["#2563EB", "#7C3AED", "#10B981", "#0B1B3A"])
    fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("Show sample documents"):
        st.dataframe(info["sample"].rename(columns={"text": "Text (first 140 characters)", "label": "Label"}),
                     hide_index=True, use_container_width=True)

    # ---- training -------------------------------------------------------------
    st.markdown("#### 2. Train")
    algo = st.selectbox("Algorithm", list(dc.ALGORITHMS), index=0)
    if st.button("🏋️ Train Model", type="primary", key="train_txt"):
        with st.spinner(f"Training {algo}..."):
            try:
                meta = dc.train_model(algo, save=True)
            except Exception:
                logger.exception("Training failed")
                st.error("❌ Training failed. Details were written to results/app.log.")
            else:
                acc = meta["metrics"]["accuracy"]
                st.success(f"✅ Trained {algo} in {meta['train_seconds']:.2f}s. Test accuracy: {acc * 100:.1f}%. "
                           "Model saved.")
                st.toast("Model trained and saved.", icon="✅")

    meta = dc.load_meta()
    if meta:
        mt = meta["metrics"]
        st.markdown("**Current saved model**")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Algorithm", meta["algorithm"])
        m2.metric("Test accuracy", f"{mt['accuracy'] * 100:.1f}%")
        m3.metric("Training time", f"{meta['train_seconds']:.2f}s")
        m4.metric("Trained at", meta["trained_at"].replace("T", " "))
        st.caption("See the **Model Evaluation** page for precision, recall, F1 and the confusion matrix. "
                   "On a shared deployment, retraining replaces the model for all visitors.")
    else:
        st.info("No saved model yet. Click **Train Model** (it takes a few seconds). "
                "The model is also created automatically the first time a document is classified.")

    # ---- try it ---------------------------------------------------------------
    st.markdown("#### 3. Try the classifier")
    has_ocr = bool(st.session_state.get("extracted_text"))
    st.button("📄 Load OCR text", disabled=not has_ocr, on_click=_use_ocr_text,
              help=None if has_ocr else "Process a document first on the Document Analysis page")
    text = st.text_area("Document text", key="clf_input", height=150,
                        placeholder="Paste document text, or load the text from Document Analysis...")
    if st.button("🔎 Classify", key="classify_txt"):
        if not text.strip():
            st.error("❌ Please enter some text first.")
        else:
            try:
                res = dc.classify_document(text)
            except Exception:
                logger.exception("Classification failed")
                st.error("❌ Classification failed. Details were written to results/app.log.")
            else:
                bump_category(res["category"])
                st.success(f"Predicted type: **{res['category']}** ({res['confidence'] * 100:.0f}% confidence)")
                if res["confidence"] < 0.6:
                    st.warning("Low confidence: the text may not look like any of the four trained types.")
                df = pd.DataFrame({"Category": list(res["probabilities"]), "Probability": list(res["probabilities"].values())})
                fig = px.bar(df, x="Probability", y="Category", orientation="h", range_x=[0, 1],
                             color_discrete_sequence=["#7C3AED"])
                fig.update_layout(yaxis_autorange="reversed", height=230, margin=dict(l=0, r=0, t=10, b=0))
                st.plotly_chart(fig, use_container_width=True)

    with st.expander("How this connects to Huawei ModelArts"):
        st.markdown(
            "ModelArts is Huawei Cloud's AI development platform. A cloud version of this page would upload "
            "the CSV files to OBS, run a training job, and deploy the result as an inference endpoint. "
            "The **Cloud Integration** page lists those steps and includes a training-script template. "
            "**This page does not use ModelArts.** All training here is local."
        )
