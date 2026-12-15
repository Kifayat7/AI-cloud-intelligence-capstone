"""Model evaluation: accuracy, precision, recall, F1, confusion matrix."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support,
)


def evaluate(model, texts, labels, class_names: list[str]) -> dict:
    """Evaluate a fitted text model (anything with .predict). Returns plain Python types (JSON-safe)."""
    preds = model.predict(texts)
    return metrics_from_predictions(list(texts), list(labels), list(preds), class_names)


def metrics_from_predictions(items, labels, preds, class_names: list[str]) -> dict:
    """Metrics from true and predicted labels. `items` are the inputs (texts or image paths), used for the error list."""
    acc = accuracy_score(labels, preds)
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
    cm = confusion_matrix(labels, preds, labels=class_names)
    report = classification_report(labels, preds, labels=class_names, output_dict=True, zero_division=0)
    wrong = [{"text": str(t), "true": y, "predicted": p} for t, y, p in zip(items, labels, preds) if y != p]
    return {
        "accuracy": float(acc),
        "precision_macro": float(p_macro), "recall_macro": float(r_macro), "f1_macro": float(f_macro),
        "precision_weighted": float(p_w), "recall_weighted": float(r_w), "f1_weighted": float(f_w),
        "confusion_matrix": cm.tolist(), "labels": list(class_names),
        "per_class": {c: {k: float(report[c][k]) for k in ("precision", "recall", "f1-score", "support")}
                      for c in class_names},
        "n_samples": int(len(labels)), "n_errors": len(wrong), "errors": wrong[:25],
    }


def per_class_table(metrics: dict) -> pd.DataFrame:
    rows = [{"Category": c, "Precision": v["precision"], "Recall": v["recall"],
             "F1-score": v["f1-score"], "Documents": int(v["support"])}
            for c, v in metrics["per_class"].items()]
    return pd.DataFrame(rows)


def confusion_figure(metrics: dict):
    """Plotly heatmap of the confusion matrix."""
    import plotly.graph_objects as go

    labels, cm = metrics["labels"], np.array(metrics["confusion_matrix"])
    fig = go.Figure(go.Heatmap(
        z=cm, x=labels, y=labels, colorscale=[[0, "#EEF5FF"], [1, "#2563EB"]],
        text=cm, texttemplate="%{text}", showscale=False,
        hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
    ))
    fig.update_layout(xaxis_title="Predicted", yaxis_title="True", yaxis_autorange="reversed",
                      margin=dict(l=10, r=10, t=10, b=10), height=380)
    return fig
