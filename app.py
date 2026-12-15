"""AI-Powered Cloud Document & Image Intelligence System: entry point and router.

Each page lives in ui/page_*.py and is imported only when opened, so heavy libraries
(PyTorch, Transformers) are loaded only when a page needs them. This keeps memory use low.
"""
import importlib

import streamlit as st

st.set_page_config(page_title="AI Cloud Intelligence System", page_icon="☁️", layout="wide")

from config.settings import APP_SUBTITLE, APP_TITLE, ensure_directories  # noqa: E402
from ui.theme import LOGO_SVG, html, install_css  # noqa: E402
from utils.helpers import get_logger  # noqa: E402

ensure_directories()
logger = get_logger("app")
install_css()

PAGES = {
    "🏠  Dashboard": "page_dashboard",
    "📄  Document Analysis": "page_document",
    "🧠  Text Intelligence": "page_text",
    "🖼️  Image Recognition": "page_vision",
    "🏋️  AI Model Training": "page_training",
    "📈  Model Evaluation": "page_evaluation",
    "🧪  AutoML Experiments": "page_automl",
    "📡  Edge AI / HiLens": "page_edge",
    "☁️  Cloud Integration": "page_cloud",
    "ℹ️  About Project": "page_about",
}

with st.sidebar:
    html(f'<div class="brand">{LOGO_SVG}<div class="name">AI Cloud<br>Intelligence</div>'
         '<div class="sub">HCCDA-AI Capstone Project</div></div>')
    st.write("")
    choice = st.radio("Navigation", list(PAGES.keys()), label_visibility="collapsed")
    st.write("")
    st.write("")
    html('<div class="status-pill"><div class="dot grey"></div>'
         '<div>Local mode · $0 cost<br>Huawei Cloud: not connected</div></div>')

html(f'<div class="hero">{LOGO_SVG}<div class="t"><h1>{APP_TITLE}</h1><p>{APP_SUBTITLE}</p></div>'
     '<div class="pill"><span class="dot green"></span>Project: HCCDA-AI Capstone</div></div>')

try:
    importlib.import_module(f"ui.{PAGES[choice]}").render()
except Exception:  # last-resort guard: one broken page never takes down the whole app
    logger.exception("Page failed: %s", choice)
    st.error("Something went wrong on this page. Details were written to results/app.log.")
