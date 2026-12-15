"""Text Intelligence: category, sentiment, keywords, summary, language."""
import csv
import io
import json
from html import escape

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import MAX_TEXT_CHARS
from modules import nlp
from ui.theme import html, show_tag
from utils.helpers import get_logger, record_operation
from utils.validators import validate_text

logger = get_logger("page_text")

EXAMPLES = {
    "Payment reminder": "Your payment is overdue. Please complete your payment immediately.",
    "Complaint": "I am very disappointed. The laptop arrived broken and nobody answers my emails.",
    "Order update": "Good news! Your order has shipped and will arrive on Friday. Track it with the link below.",
    "Meeting": "Can we schedule a meeting on Tuesday afternoon to discuss the project budget?",
}


def _set_text(value: str) -> None:
    st.session_state["nlp_input"] = value


def render() -> None:
    st.subheader("🧠 Text Intelligence (NLP)")
    show_tag("local")
    st.caption("Category, sentiment, keywords, summary and language, all computed by local models. "
               "Nothing is sent to a cloud API.")

    c1, c2 = st.columns([1, 3])
    with c1:
        has_ocr = bool(st.session_state.get("extracted_text"))
        st.button("📄 Load OCR text", disabled=not has_ocr, use_container_width=True,
                  help="Uses the text from the Document Analysis page" if has_ocr
                  else "Process a document first on the Document Analysis page",
                  on_click=lambda: _set_text(st.session_state.get("extracted_text", "")[:MAX_TEXT_CHARS]))
    with c2:
        cols = st.columns(len(EXAMPLES))
        for col, (name, text) in zip(cols, EXAMPLES.items()):
            col.button(name, key=f"ex_{name}", use_container_width=True, on_click=_set_text, args=(text,))

    text = st.text_area("Enter text to analyse", key="nlp_input", height=180,
                        placeholder="Type or paste text here, or click an example above...")
    use_hf = st.checkbox("Use the Hugging Face sentiment model instead of the lightweight engine",
                         value=False, help="Needs `pip install transformers` and downloads about 250 MB the first time. "
                                           "It is an optional extra and is not one of the project's three main models.")
    if st.button("🔍 Analyze Text", type="primary"):
        check = validate_text(text)
        if not check.ok:
            st.error(f"❌ {check.message}")
            return
        with st.spinner("Analysing... (the first sentiment run may download a model)"):
            result = nlp.analyze_text(text, use_transformers=use_hf)
        record_operation("text_analyses")
        st.session_state["nlp_result"] = result
        if result.get("category") and result.get("sentiment"):
            st.session_state["last_text"] = {
                "category": result["category"]["category"], "sentiment": result["sentiment"]["label"],
                "keywords": [k["keyword"] for k in (result.get("keywords") or [])]}

    result = st.session_state.get("nlp_result")
    if not result:
        return
    if result["errors"]:
        st.warning("Some analyses failed: " + ", ".join(result["errors"]) + ". Details are in results/app.log.")

    cat, sent, lang = result.get("category"), result.get("sentiment"), result.get("language")
    m1, m2, m3, m4 = st.columns(4)
    if cat:
        m1.metric("Category", cat["category"] if not cat["uncertain"] else "Uncertain",
                  f"{cat['confidence'] * 100:.0f}% confidence", delta_color="off")
    if sent:
        icon = {"Positive": "😊", "Negative": "😟", "Neutral": "😐"}.get(sent["label"], "")
        m2.metric("Sentiment", f"{sent['label']} {icon}", f"score {sent['score']:.2f}", delta_color="off")
    if lang:
        m3.metric("Language", lang["language"], f"{lang['confidence'] * 100:.0f}% confidence", delta_color="off")
    m4.metric("Size", f"{result['words']} words")

    if sent:
        st.caption(f"Sentiment engine: **{sent['engine']}**" + (f". ℹ️ {sent['note']}" if sent.get("note") else ""))
    if cat and cat["uncertain"]:
        st.warning("The category model is not confident about this text. It knows only 6 message types.")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Category probabilities")
        if cat:
            df = pd.DataFrame({"Category": list(cat["probabilities"]), "Probability": list(cat["probabilities"].values())})
            fig = px.bar(df, x="Probability", y="Category", orientation="h", range_x=[0, 1],
                         color_discrete_sequence=["#7C3AED"])
            fig.update_layout(yaxis_autorange="reversed", height=300, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("#### Keywords")
        if result.get("keywords"):
            html('<div class="chips">' + "".join(f"<span>{escape(k['keyword'])}</span>"
                                                 for k in result["keywords"]) + "</div>")
            st.dataframe(pd.DataFrame(result["keywords"]), hide_index=True, use_container_width=True)
        else:
            st.write("No keywords found.")
        st.markdown("#### Summary")
        if result.get("summary"):
            st.write(result["summary"]["summary"] or "—")
            st.caption(f"{result['summary']['method']}. {result['summary']['note']}")

    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Field", "Value"])
    w.writerows(nlp.flatten_for_csv(result))
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("⬇️ Download JSON", data=json.dumps(result, indent=2, default=str).encode("utf-8"),
                       file_name="text_analysis.json", mime="application/json", use_container_width=True)
    d2.download_button("⬇️ Download CSV", data=buf.getvalue().encode("utf-8-sig"),
                       file_name="text_analysis.csv", mime="text/csv", use_container_width=True)
