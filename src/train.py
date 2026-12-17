from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DATA_PATH = Path("data/processed/credit_risk_clean.csv")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "loan_status"
CAT_COLS = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]
NUM_COLS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "income_to_loan",
]

# Assumed relative business costs for threshold optimization
COST_FN = 5.0  # Approving a loan that defaults (missed default)
COST_FP = 1.0  # Rejecting a good borrower (lost interest opportunity)


def find_optimal_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    thresholds = np.linspace(0.05, 0.95, 91)
    best_t = 0.5
    best_cost = float("inf")
    for t in thresholds:
        preds = (probs >= t).astype(int)
        fn = int(((y_true == 1) & (preds == 0)).sum())
        fp = int(((y_true == 0) & (preds == 1)).sum())
        cost = COST_FN * fn + COST_FP * fp
        if cost < best_cost:
            best_cost = cost
            best_t = float(t)
    return round(best_t, 2), round(best_cost / len(y_true), 4)


def evaluate(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "threshold": threshold,
    }


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df[CAT_COLS + NUM_COLS]
    y = df[TARGET].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)} | Pos weight: {pos_weight:.2f}")

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUM_COLS),
            ("cat", cat_pipe, CAT_COLS),
        ]
    )

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=14,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = {}
    best_name = None
    best_pr_auc = -1.0
    best_pipe = None
    best_threshold = 0.5

    for name, model in candidates.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        opt_t, avg_cost = find_optimal_threshold(y_test, probs)
        metrics = evaluate(y_test, probs, opt_t)
        metrics["avg_cost_per_app"] = avg_cost
        results[name] = metrics

        print(
            f"{name:18s} -> ROC-AUC: {metrics['roc_auc']:.4f} | PR-AUC: {metrics['pr_auc']:.4f} "
            f"| Recall: {metrics['recall']:.4f} | Precision: {metrics['precision']:.4f} "
            f"| Opt Thr: {opt_t:.2f} | Avg Cost: {avg_cost:.4f}"
        )

        if metrics["pr_auc"] > best_pr_auc:
            best_pr_auc = metrics["pr_auc"]
            best_name = name
            best_pipe = pipe
            best_threshold = opt_t

    joblib.dump(best_pipe, MODELS_DIR / "best_model.joblib")

    metadata = {
        "best_model": best_name,
        "optimal_threshold": best_threshold,
        "cost_fn": COST_FN,
        "cost_fp": COST_FP,
        "metrics": results,
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "categories": {c: sorted(df[c].dropna().unique().tolist()) for c in CAT_COLS},
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"\nSaved best model ({best_name}, thr={best_threshold}) -> models/best_model.joblib")


if __name__ == "__main__":
    main()
