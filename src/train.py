"""Train and compare credit-risk classifiers with strict train/test separation."""

import argparse
import json
import os
from typing import Any, Dict, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.data import load_german_credit
from src.preprocess import build_preprocessor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def get_candidate_models(random_state: int = 42) -> Dict[str, Any]:
    """Return baseline and ensemble classifiers to benchmark."""
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=random_state
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            random_state=random_state
        ),
    }


def evaluate_model(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    """Compute held-out classification metrics."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    return {
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
    }


def save_plots(
    fitted_models: Dict[str, Pipeline],
    best_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    reports_dir: str,
) -> None:
    """Save ROC comparison curve, confusion matrix, and permutation importance plots."""
    os.makedirs(reports_dir, exist_ok=True)

    # 1. ROC curve comparison across all models
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, pipe in fitted_models.items():
        RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random chance")
    ax.set_title("ROC Curve Comparison — Credit Risk Models")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(reports_dir, "roc_curve.png"), dpi=150)
    plt.close(fig)

    # 2. Confusion matrix for the winning model
    best_pipe = fitted_models[best_name]
    cm = confusion_matrix(y_test, best_pipe.predict(X_test))
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Good (0)", "Bad (1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix — {best_name}")
    fig.tight_layout()
    fig.savefig(os.path.join(reports_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # 3. Permutation feature importance on held-out test set
    perm = permutation_importance(
        best_pipe,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42,
        scoring="roc_auc",
    )
    importances = pd.Series(perm.importances_mean, index=X_test.columns).sort_values()
    top_k = importances.tail(min(12, len(importances)))
    fig, ax = plt.subplots(figsize=(7, 5))
    top_k.plot(kind="barh", ax=ax, color="#1d4e89")
    ax.set_title(f"Top Feature Importances (Permutation, ROC-AUC) — {best_name}")
    ax.set_xlabel("Mean decrease in ROC-AUC")
    fig.tight_layout()
    fig.savefig(os.path.join(reports_dir, "feature_importance.png"), dpi=150)
    plt.close(fig)


def train_and_compare(
    X: pd.DataFrame,
    y: pd.Series,
    model_path: str = "models/credit_risk_model.joblib",
    reports_dir: str = "reports",
    test_size: float = 0.2,
    random_state: int = 42,
    cv_splits: int = 5,
    generate_plots: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    """Split data first (no leakage), run stratified CV, select best ROC-AUC model, and save artifacts."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    results: Dict[str, Any] = {}
    fitted_models: Dict[str, Pipeline] = {}

    for name, estimator in get_candidate_models(random_state=random_state).items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_train)),
                ("classifier", estimator),
            ]
        )
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        test_metrics = evaluate_model(pipe, X_test, y_test)
        results[name] = {
            "cv_roc_auc_mean": float(np.mean(cv_scores)),
            "cv_roc_auc_std": float(np.std(cv_scores)),
            "test_metrics": test_metrics,
        }
        fitted_models[name] = pipe

    best_name = max(results, key=lambda k: results[k]["cv_roc_auc_mean"])
    best_pipeline = fitted_models[best_name]

    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    joblib.dump(best_pipeline, model_path)

    summary = {
        "best_model": best_name,
        "dataset_rows": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate_bad_credit": float(y.mean()),
        "models": results,
    }
    with open(os.path.join(reports_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if generate_plots:
        save_plots(fitted_models, best_name, X_test, y_test, reports_dir)

    return best_name, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate credit risk models.")
    parser.add_argument("--data", type=str, default=None, help="Optional local CSV path.")
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/credit_risk_model.joblib",
        help="Path to save the winning pipeline artifact.",
    )
    parser.add_argument("--reports-dir", type=str, default="reports", help="Output folder for metrics & plots.")
    parser.add_argument("--no-plots", action="store_true", help="Skip plot generation.")
    args = parser.parse_args()

    print("Loading dataset...")
    X, y = load_german_credit(args.data)
    print(f"Loaded {len(X)} rows, {X.shape[1]} features (bad-credit rate: {y.mean():.1%})")

    best_name, summary = train_and_compare(
        X,
        y,
        model_path=args.model_path,
        reports_dir=args.reports_dir,
        generate_plots=not args.no_plots,
    )
    print(f"\nBest model (by 5-fold CV ROC-AUC): {best_name}")
    for name, info in summary["models"].items():
        m = info["test_metrics"]
        print(
            f"  {name:<24} | CV AUC: {info['cv_roc_auc_mean']:.3f} +/- {info['cv_roc_auc_std']:.3f} "
            f"| Test AUC: {m['roc_auc']:.3f} | Recall: {m['recall']:.3f} | F1: {m['f1']:.3f}"
        )
    print(f"\nSaved model to {args.model_path} and metrics/plots to {args.reports_dir}/")


if __name__ == "__main__":
    main()
