"""About Project: goals, architecture, honest status, limitations, interview notes."""
import pandas as pd
import streamlit as st

from modules import vision
from ui.theme import html, tag

ARCH = """
digraph G {
  rankdir=TB; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];
  ui [label="Streamlit UI (app.py + ui/)", fillcolor="#DBEAFE"];
  ocr [label="modules/ocr.py\\nEasyOCR + CRAFT", fillcolor="#D1FAE5"];
  nlp [label="modules/nlp.py\\nscikit-learn, VADER, langdetect", fillcolor="#D1FAE5"];
  vis [label="modules/vision.py\\nYOLO26 classify + detect", fillcolor="#D1FAE5"];
  ml  [label="document_classifier.py\\nautoml.py, model_evaluation.py", fillcolor="#D1FAE5"];
  edge [label="edge/hilens_demo.py\\n(local simulation)", fillcolor="#EDE9FE"];
  cloud [label="cloud/*.py adapters\\n(disabled by default)", fillcolor="#FEF3C7"];
  ui -> ocr; ui -> nlp; ui -> vis; ui -> ml; ui -> edge; ui -> cloud [style=dashed];
}
"""

STATUS = [
    ("Dashboard", "Local, live", "Counters and charts use real activity; sample data is labelled."),
    ("Document Analysis", "Local, live", "EasyOCR with the pretrained CRAFT detector (RapidOCR optional); PDF and image; rule-based field extraction."),
    ("Text Intelligence", "Local, live", "scikit-learn category, VADER sentiment (optional Hugging Face model), keywords, summary, language."),
    ("Image Recognition", "Local, live", "Pretrained YOLO26n-cls (classify) and YOLO26n (detect objects with boxes)."),
    ("AI Model Training", "Local, live", "Fine-tunes your pretrained YOLO26n-cls on synthetic page images; plus a scikit-learn text classifier."),
    ("Model Evaluation", "Local, live", "Accuracy, precision, recall, F1, confusion matrix and mistakes for both classifiers."),
    ("AutoML Experiments", "Local, live", "Compares fine-tuning settings and four text algorithms. NOT ModelArts AutoML."),
    ("Edge AI / HiLens", "Local, live + explained", "Timing demo and real ONNX export of the YOLO models. No HiLens device or deployment."),
    ("Cloud Integration", "SDK-checked, not live-tested", "OBS, OCR, NLP and Vision adapters use the real Huawei SDKs and were checked against a local mock server. "
     "Never tested with a real account. ModelArts and HiLens are documentation plus a ready-to-upload package."),
]


def render() -> None:
    st.subheader("ℹ️ About This Project")
    html(tag("local"))
    st.markdown(
        "**AI-Powered Cloud Document & Image Intelligence System** is a capstone project for the Huawei Cloud "
        "HCCDA-AI course. It combines OCR, NLP, computer vision, machine learning, AutoML-style experiments and "
        "edge-AI concepts in one web application that runs entirely on free, open-source tools."
    )
    st.markdown("#### Problem and objectives")
    st.markdown(
        "Organisations receive documents and images in many forms and need to extract information, understand "
        "text and sort files quickly. Cloud AI services are powerful but cost money. Objectives:\n"
        "- build a working, **zero-cost** local AI platform;\n"
        "- structure it so Huawei Cloud services can be added later through optional adapters;\n"
        "- show the full ML lifecycle (data, training, evaluation, deployment ideas);\n"
        "- be honest about what is real, what is simulated and what is only an integration point."
    )
    st.markdown("#### Architecture")
    st.graphviz_chart(ARCH)
    st.markdown("#### Honest feature status")
    st.dataframe(pd.DataFrame(STATUS, columns=["Page", "Status", "Notes"]), hide_index=True, use_container_width=True)

    st.markdown("#### Pretrained models used")
    st.dataframe(pd.DataFrame(vision.model_inventory()), hide_index=True, use_container_width=True)
    st.caption("These are existing pretrained models, used as they are. Nothing was trained from scratch for OCR or vision. "
               "The only model trained in this project is the small scikit-learn document classifier. "
               "Ultralytics YOLO is AGPL-3.0 licensed; see the README.")

    st.markdown("#### Technologies")
    st.markdown("Python · Streamlit · PyTorch · Ultralytics YOLO26 · EasyOCR (CRAFT) · scikit-learn · PyMuPDF · Plotly · "
                "optional Huawei Cloud SDKs (OBS, OCR) and ModelArts concepts.")

    st.markdown("#### Limitations")
    st.markdown(
        "- The document datasets (text and images) are **synthetic**; scores are optimistic.\n"
        "- Field extraction uses simple rules and will miss unusual layouts.\n"
        "- The classifier knows only 1,000 ImageNet classes and the detector only 80 COCO classes.\n"
        "- Free hosting has little memory, so one heavy model is kept loaded at a time and first use can be slow.\n"
        "- Huawei Cloud adapters were checked against the real SDK code and a local mock server, **not** a live account; ModelArts and HiLens are not automated.\n"
        "- Counters are app-wide and reset when the app restarts."
    )
    st.markdown("#### Future improvements")
    st.markdown(
        "Train on real labelled documents · layout-aware extraction · verify and wire in Huawei OCR/NLP adapters · "
        "train on ModelArts and serve through an endpoint · export a quantised model and test on a HiLens device · "
        "user accounts and persistent storage."
    )
    with st.expander("How to explain this project in an interview"):
        st.markdown(
            "- *What did you build?* A modular AI app: OCR, NLP, vision, a trained classifier and model comparison.\n"
            "- *Why local models?* Zero budget. Huawei services are isolated behind adapters, so swapping is easy.\n"
            "- *What is real vs simulated?* Every page labels it. No Huawei service is claimed as connected.\n"
            "- *How did you evaluate?* Held-out test set, accuracy/precision/recall/F1, confusion matrix, cross-validation.\n"
            "- *What would you do next?* Real data, ModelArts training and an inference endpoint, edge deployment."
        )
