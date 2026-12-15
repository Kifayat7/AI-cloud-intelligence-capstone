"""Dashboard: summary cards and charts. Uses real application data when it exists."""
from html import escape

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import DOC_CATEGORIES
from modules import document_classifier as dc
from ui.theme import html, stat_card, tag
from utils.helpers import load_metrics

COLORS = ["#2563EB", "#7C3AED", "#10B981", "#0B1B3A"]


def _model_metrics():
    meta = dc.load_meta()
    return meta["metrics"] if meta else None


def render() -> None:
    m = load_metrics()
    docs, texts, imgs = m["documents_processed"], m["text_analyses"], m["images_recognized"]
    total = docs + texts + imgs
    mm = _model_metrics()
    acc_txt = f"{mm['accuracy'] * 100:.1f}%" if mm else "Not trained yet"

    cols = st.columns(5)
    with cols[0]: stat_card("📄", "Documents Processed", docs, "#2563EB")
    with cols[1]: stat_card("🧠", "Text Analysed", texts, "#7C3AED")
    with cols[2]: stat_card("🖼️", "Images Recognized", imgs, "#10B981")
    with cols[3]: stat_card("📊", "Model Accuracy", acc_txt, "#7C3AED", small=not mm)
    with cols[4]: stat_card("⚡", "Total AI Operations", total, "#2563EB")
    st.caption("Counters are app-wide for this deployment (shared by all visitors) and reset if the app restarts.")

    # ---- module cards -------------------------------------------------------
    c1, c2, c3 = st.columns(3)
    with c1:
        last = st.session_state.get("last_document")
        if last:
            f = last["fields"]
            rows = "<br>".join(f"{escape(k)}: {escape(str(f.get(k) or 'Not found'))}"
                               for k in ("Invoice Number", "Customer Name", "Date", "Total Amount"))
            body = (f"{tag('live')}<div class='upload'>Your last document: <b>{escape(last['file'])}</b>"
                    f"<small>Engine: {escape(last.get('engine', ''))}</small></div>"
                    f"<div class='out'><b class='t'>✅ Extracted fields</b>{rows}</div>")
        else:
            body = (f"{tag('demo')}<div class='upload'>☁️⬆️ Upload PDF or Image"
                    "<small>Open \"Document Analysis\" in the sidebar</small></div>"
                    "<div class='out'><b class='t'>✅ Example output</b>Invoice No: INV-1024<br>"
                    "Customer: ABC Company<br>Date: 05-12-2026<br>Total: $450</div>")
        html(f'<div class="mcard"><div class="h" style="--c:#2563EB">📄 1. Document Analysis (OCR)</div>'
             f'<div class="b">{body}</div></div>')
    with c2:
        last = st.session_state.get("last_text")
        if last:
            kws = ", ".join(escape(k) for k in last["keywords"][:5]) or "none"
            body = (f"{tag('live')}<b>Your last analysis:</b><div class='out purple' style='margin-top:8px'><ul>"
                    f"<li>Category: {escape(last['category'])}</li><li>Sentiment: {escape(last['sentiment'])}</li>"
                    f"<li>Keywords: {kws}</li></ul></div>")
        else:
            body = (f"{tag('demo')}<b>Example analysis result:</b><div class='out purple' style='margin-top:8px'><ul>"
                    "<li>Category: Payment Reminder</li><li>Sentiment: Negative 😟</li>"
                    "<li>Keywords: payment, overdue, immediately</li></ul></div>")
        html(f'<div class="mcard"><div class="h" style="--c:#7C3AED">🧠 2. Text Intelligence (NLP)</div>'
             f'<div class="b">{body}</div></div>')
    with c3:
        last = st.session_state.get("last_image")
        if last:
            items = "".join(f"<li>{escape(p['label'])} ({p['confidence'] * 100:.0f}%)</li>"
                            for p in last["predictions"][:3])
            body = (f"{tag('live')}<b>Your last image:</b> {escape(last['file'])}"
                    f"<div class='out green' style='margin-top:8px'><ul>{items}</ul></div>")
        else:
            body = (f"{tag('demo')}<b>Example detected objects:</b><div class='out green' style='margin-top:8px'>"
                    "<ul><li>Laptop (98%)</li><li>Desk (92%)</li></ul></div>")
        html(f'<div class="mcard"><div class="h" style="--c:#10B981">🖼️ 3. Image Recognition (Vision)</div>'
             f'<div class="b">{body}</div></div>')

    # ---- evaluation + automl/edge ------------------------------------------
    d1, d2 = st.columns([1.15, 1])
    with d1:
        if mm:
            pct, kind = round(mm["accuracy"] * 100), "live"
            vals = (f"{mm['precision_macro']:.2f}", f"{mm['recall_macro']:.2f}", f"{mm['f1_macro']:.2f}")
        else:
            pct, kind, vals = 95, "demo", ("0.95", "0.94", "0.95")
        html(f"""<div class="mcard"><div class="h" style="--c:#F59E0B">📋 4. AI Model Evaluation (local scikit-learn)</div>
        <div class="b" style="min-height:190px">{tag(kind)}
        <div class="metrics-row"><div class="gauge" style="--p:{pct}"><div class="in">{pct}%<small>Accuracy</small></div></div>
        <div><b>Metrics (macro average):</b><ul style="margin:6px 0 0 0;padding-left:20px;line-height:1.7">
        <li>Precision: {vals[0]}</li><li>Recall: {vals[1]}</li><li>F1-Score: {vals[2]}</li></ul></div>
        <div class="bars"><span style="height:35%"></span><span style="height:55%"></span>
        <span style="height:75%"></span><span style="height:100%"></span></div></div></div></div>""")
    with d2:
        best, edge = m.get("automl_best"), m.get("edge_demo")
        auto_html = (f"<div class='chk ok'>✔</div><div><b>AutoML-style experiment done</b><br>"
                     f"<span style='color:#64748B'>Best: {escape(best['algorithm'])} (F1 {best['f1']:.3f}), local scikit-learn</span></div>"
                     if best else
                     "<div class='chk no'>⏳</div><div><b>AutoML Experiments</b><br>"
                     "<span style='color:#64748B'>Not run yet (local scikit-learn)</span></div>")
        edge_html = (f"<div class='chk ok'>✔</div><div><b>Local edge-style demo run</b><br>"
                     f"<span style='color:#64748B'>{escape(edge['model'])}: {edge['latency_ms']} ms. Not real HiLens.</span></div>"
                     if edge else
                     "<div class='chk no'>⏳</div><div><b>Edge AI</b><br>"
                     "<span style='color:#64748B'>Local demo only. HiLens is not deployed.</span></div>")
        html(f"""<div class="mcard"><div class="h" style="--c:#06B6D4">🧪 5. AutoML &amp; Edge AI (HiLens)</div>
        <div class="b" style="min-height:190px"><div class="two"><div>{auto_html}</div><div>{edge_html}</div></div></div></div>""")

    # ---- charts (always four, brief requirement) ----------------------------
    st.markdown("### Analytics")
    a1, a2 = st.columns(2)
    with a1:
        st.subheader("Document processing activity")
        if m["activity_log"]:
            st.caption("✅ Live application data")
            df = pd.DataFrame(m["activity_log"])
            df["date"] = df["time"].str[:10]
            g = df.groupby(["date", "type"]).size().reset_index(name="count")
            st.plotly_chart(px.bar(g, x="date", y="count", color="type", barmode="group",
                                   color_discrete_sequence=COLORS), use_container_width=True)
        else:
            st.caption("🧪 Sample data: no activity yet")
            demo = pd.DataFrame({"day": ["Mon", "Tue", "Wed", "Thu", "Fri"], "operations": [3, 5, 2, 7, 4]})
            st.plotly_chart(px.bar(demo, x="day", y="operations", color_discrete_sequence=[COLORS[0]]),
                            use_container_width=True)
    with a2:
        st.subheader("AI service usage")
        if total:
            st.caption("✅ Live application data")
            usage = pd.DataFrame({"service": ["OCR", "NLP", "Vision"], "count": [docs, texts, imgs]})
        else:
            st.caption("🧪 Sample data: no activity yet")
            usage = pd.DataFrame({"service": ["OCR", "NLP", "Vision"], "count": [5, 3, 2]})
        st.plotly_chart(px.pie(usage, names="service", values="count", hole=0.5,
                               color_discrete_sequence=COLORS), use_container_width=True)
    b1, b2 = st.columns(2)
    with b1:
        st.subheader("Document category distribution")
        counts = m.get("category_counts") or {}
        if counts:
            st.caption("✅ Live: categories predicted by the document classifier")
            cats = pd.DataFrame({"category": list(counts), "count": list(counts.values())})
        else:
            st.caption("🧪 Sample data: no documents classified yet")
            cats = pd.DataFrame({"category": DOC_CATEGORIES, "count": [12, 6, 9, 4]})
        st.plotly_chart(px.bar(cats, x="category", y="count", color="category",
                               color_discrete_sequence=COLORS), use_container_width=True)
    with b2:
        st.subheader("Model performance")
        if mm:
            st.caption("✅ Live: the saved document classifier on the test set")
            perf = pd.DataFrame({"metric": ["Accuracy", "Precision", "Recall", "F1-score"],
                                 "score": [mm["accuracy"], mm["precision_macro"], mm["recall_macro"], mm["f1_macro"]]})
        else:
            st.caption("🧪 Sample data: train a model on the AI Model Training page")
            perf = pd.DataFrame({"metric": ["Accuracy", "Precision", "Recall", "F1-score"],
                                 "score": [0.92, 0.91, 0.90, 0.90]})
        st.plotly_chart(px.bar(perf, x="metric", y="score", range_y=[0, 1],
                               color_discrete_sequence=[COLORS[1]]), use_container_width=True)
