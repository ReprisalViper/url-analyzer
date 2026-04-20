import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42


def metric_dict(y_true, y_pred, y_prob):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model", default="all", choices=["all", "dummy", "logreg", "rf", "xgb"])
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    (run_dir / "models").mkdir(parents=True, exist_ok=True)
    (run_dir / "data").mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    feature_cols = [c for c in df.columns if c not in {"url", "label", "source"}]

    train_val, test = train_test_split(df, test_size=0.15, stratify=df["label"], random_state=SEED)
    val_frac = 0.15 / 0.85
    train, val = train_test_split(train_val, test_size=val_frac, stratify=train_val["label"], random_state=SEED)

    train.to_csv(run_dir / "data" / "train_set.csv", index=False)
    val.to_csv(run_dir / "data" / "val_set.csv", index=False)
    test.to_csv(run_dir / "data" / "test_set.csv", index=False)

    X_train, y_train = train[feature_cols], train["label"]
    X_val, y_val = val[feature_cols], val["label"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    candidates = {
        "dummy": (DummyClassifier(strategy="prior"), {}),
        "logreg": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, solver="lbfgs"))
            ]),
            {
                "clf__C": [0.1, 1.0, 5.0, 10.0],
                "clf__class_weight": [None, "balanced"],
                "clf__max_iter": [1000],
            }
        ),
        "rf": (
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {
                "n_estimators": [300, 500],
                "max_depth": [None, 12, 24],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2],
                "max_features": ["sqrt", 0.5],
                "class_weight": [None, "balanced_subsample"],
            }
        ),
        "xgb": (
            XGBClassifier(objective="binary:logistic", eval_metric="logloss", tree_method="hist", random_state=SEED, n_jobs=-1),
            {
                "n_estimators": [300, 500],
                "max_depth": [4, 6, 8],
                "learning_rate": [0.03, 0.1],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.8, 1.0],
                "min_child_weight": [1, 5],
                "reg_lambda": [1.0, 5.0],
            }
        ),
    }

    selected = candidates if args.model == "all" else {args.model: candidates[args.model]}
    rows = []
    best_name, best_model, best_val_f1 = None, None, -1.0

    for name, (estimator, grid) in selected.items():
        if grid:
            search = GridSearchCV(estimator, grid, scoring="f1", cv=cv, n_jobs=-1, refit=True)
            search.fit(X_train, y_train)
            model = search.best_estimator_
            best_params = search.best_params_
            cv_best = float(search.best_score_)
        else:
            estimator.fit(X_train, y_train)
            model = estimator
            best_params = {"strategy": "prior"}
            cv_best = None

        val_prob = model.predict_proba(X_val)[:, 1]
        val_pred = (val_prob >= 0.5).astype(int)
        val_metrics = metric_dict(y_val, val_pred, val_prob)

        rows.append({
            "model": name,
            "cv_f1": cv_best,
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_roc_auc": val_metrics["roc_auc"],
            "best_params": json.dumps(best_params),
        })

        if val_metrics["f1"] > best_val_f1:
            best_name, best_model, best_val_f1 = name, model, val_metrics["f1"]

    summary = pd.DataFrame(rows).sort_values("val_f1", ascending=False)
    summary.to_csv(run_dir / "metrics" / "validation_summary.csv", index=False)

    train_full = pd.concat([train, val], ignore_index=True)
    X_full, y_full = train_full[feature_cols], train_full["label"]
    best_model.fit(X_full, y_full)

    joblib.dump(best_model, run_dir / "models" / "best_model.joblib")
    with open(run_dir / "models" / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "feature_columns": feature_cols,
            "best_model_name": best_name,
            "label_semantics": {"0": "phishing", "1": "legitimate"},
            "seed": SEED,
            "threshold": 0.5,
        }, f, indent=2)

    print(summary)
    print(f"best_model={best_name}")


if __name__ == "__main__":
    main()
