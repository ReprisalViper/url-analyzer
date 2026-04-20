import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def get_estimator(model):
    return model.named_steps["clf"] if hasattr(model, "named_steps") else model


def metric_dict(y_true, y_pred, y_prob):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def save_confusion_matrix(cm, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.imshow(cm)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1], labels=["Phishing", "Legitimate"])
    ax.set_yticks([0, 1], labels=["Phishing", "Legitimate"])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_feature_importance(estimator, feature_cols, output_path: Path) -> None:
    values = None
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        values = abs(estimator.coef_).ravel()

    if values is None:
        return

    importance = pd.Series(values, index=feature_cols).sort_values(ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(8, 6))
    importance.sort_values().plot(kind="barh", ax=ax)
    ax.set_title("Top 20 Feature Importances")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_explanation_summary(estimator, feature_cols, output_path: Path) -> None:
    """
    Saves a SHAP-style fallback explanation chart without requiring the shap package.
    For tree models this uses feature_importances_. For linear models it uses abs(coef_).
    """
    values = None
    title = "Explanation Summary"

    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
        title = "Explanation Summary (Feature Importance Fallback)"
    elif hasattr(estimator, "coef_"):
        values = abs(estimator.coef_).ravel()
        title = "Explanation Summary (Absolute Coefficients)"

    if values is None:
        return

    summary = pd.Series(values, index=feature_cols).sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(8, 6))
    summary.sort_values().plot(kind="barh", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Contribution strength")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    model = joblib.load(run_dir / "models" / "best_model.joblib")
    meta = json.loads((run_dir / "models" / "metadata.json").read_text(encoding="utf-8"))
    test = pd.read_csv(run_dir / "data" / "test_set.csv")

    feature_cols = meta["feature_columns"]
    X_test = test[feature_cols]
    y_test = test["label"]

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= meta.get("threshold", 0.5)).astype(int)

    metrics = metric_dict(y_test, y_pred, y_prob)
    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    save_confusion_matrix(confusion_matrix(y_test, y_pred), metrics_dir / "confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax)
    fig.tight_layout()
    fig.savefig(metrics_dir / "roc_curve.png", dpi=200)
    plt.close(fig)

    estimator = get_estimator(model)
    save_feature_importance(estimator, feature_cols, metrics_dir / "feature_importance.png")
    save_explanation_summary(estimator, feature_cols, metrics_dir / "explanation_summary.png")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
