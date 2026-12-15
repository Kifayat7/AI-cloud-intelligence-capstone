"""AutoML-style experiments: compare several algorithms on the same data.

This is a LOCAL scikit-learn comparison. It is NOT Huawei ModelArts AutoML/ExeML.
"""
from __future__ import annotations

import time
from typing import Callable, Optional

import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from config.settings import DOC_CATEGORIES
from modules import document_classifier as dc
from modules import model_evaluation

# Small search grids used when "tune hyper-parameters" is switched on.
PARAM_GRIDS = {
    "Logistic Regression": {"clf__C": [0.5, 2, 10]},
    "Random Forest": {"clf__n_estimators": [100, 200], "clf__max_depth": [None, 20]},
    "Support Vector Machine": {"clf__C": [0.5, 1, 5]},
    "Naive Bayes": {"clf__alpha": [0.1, 0.3, 1.0]},
}


def run_experiments(algorithms: list[str], cv_folds: int = 3, tune: bool = False,
                    progress: Optional[Callable[[str], None]] = None) -> dict:
    """Train each algorithm, evaluate on the test set, and cross-validate on the training set.

    Returns {'rows': [...], 'pipelines': {name: fitted_pipeline}, 'best': name, 'metrics': {name: full metrics}}.
    """
    if not algorithms:
        raise ValueError("Choose at least one algorithm.")
    notify = progress or (lambda m: None)
    train, test = dc.load_data()
    X_tr, y_tr = list(train["text"]), list(train["label"])
    X_te, y_te = list(test["text"]), list(test["label"])
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    rows, pipelines, all_metrics = [], {}, {}
    for name in algorithms:
        notify(f"Training {name}...")
        pipe = dc.build_pipeline(name)
        search_seconds, best_params = 0.0, ""
        if tune:
            notify(f"Searching settings for {name}...")
            t0 = time.perf_counter()
            search = GridSearchCV(pipe, PARAM_GRIDS[name], cv=3, scoring="f1_macro", n_jobs=1)
            search.fit(X_tr, y_tr)
            search_seconds = time.perf_counter() - t0
            pipe = search.best_estimator_
            best_params = ", ".join(f"{k.split('__')[1]}={v}" for k, v in search.best_params_.items())
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        train_seconds = time.perf_counter() - t0
        metrics = model_evaluation.evaluate(pipe, X_te, y_te, DOC_CATEGORIES)
        notify(f"Cross-validating {name} ({cv_folds} folds)...")
        cv_scores = cross_val_score(dc.build_pipeline(name) if not tune else pipe, X_tr, y_tr,
                                    cv=cv, scoring="f1_macro", n_jobs=1)
        rows.append({
            "Algorithm": name,
            "Accuracy": round(metrics["accuracy"], 4),
            "Precision": round(metrics["precision_macro"], 4),
            "Recall": round(metrics["recall_macro"], 4),
            "F1-score": round(metrics["f1_macro"], 4),
            f"CV F1 ({cv_folds}-fold)": f"{np.mean(cv_scores):.3f} ± {np.std(cv_scores):.3f}",
            "Training time (s)": round(train_seconds, 3),
            "Search time (s)": round(search_seconds, 2) if tune else None,
            "Best settings": best_params or "defaults",
        })
        pipelines[name] = pipe
        all_metrics[name] = {"metrics": metrics, "train_seconds": train_seconds}
    best = max(rows, key=lambda r: (r["F1-score"], -r["Training time (s)"]))["Algorithm"]
    return {"rows": rows, "pipelines": pipelines, "best": best, "metrics": all_metrics,
            "n_train": len(X_tr), "n_test": len(X_te), "tuned": tune, "cv_folds": cv_folds}


def activate(result: dict, algorithm: str) -> dict:
    """Make one of the experiment models the active document classifier."""
    info = result["metrics"][algorithm]
    return dc.save_model(result["pipelines"][algorithm], algorithm, info["metrics"],
                         info["train_seconds"], result["n_train"], source="AutoML Experiments page")
