from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional
import json

from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path("models/best_model.joblib")
META_PATH = Path("models/model_metadata.json")

app = FastAPI(
    title="Credit Risk Scoring API",
    description="Predicts loan default probability using cost-sensitive thresholding and SHAP explanations.",
    version="1.0.0",
)


class LoanApplication(BaseModel):
    person_age: int = Field(..., ge=18, le=95, examples=[28])
    person_income: float = Field(..., gt=0, examples=[65000])
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"] = Field(..., examples=["RENT"])
    person_emp_length: Optional[float] = Field(None, ge=0, le=60, examples=[4.0])
    loan_intent: Literal[
        "PERSONAL",
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION",
    ] = Field(..., examples=["DEBTCONSOLIDATION"])
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"] = Field(..., examples=["C"])
    loan_amnt: float = Field(..., gt=0, examples=[12000])
    loan_int_rate: Optional[float] = Field(None, ge=0, le=40, examples=[13.5])
    cb_person_default_on_file: Literal["Y", "N"] = Field(..., examples=["N"])
    cb_person_cred_hist_length: int = Field(..., ge=0, le=60, examples=[5])


@lru_cache(maxsize=1)
def load_artifacts():
    pipeline = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text())
    return pipeline, meta


def compute_shap_factors(pipeline, input_df: pd.DataFrame, top_k: int = 5) -> list[dict]:
    prep = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    X_trans = prep.transform(input_df)
    raw_names = prep.get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in raw_names]

    contribs = None

    # 1. Exact TreeSHAP via shap.TreeExplainer
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_trans)
        if isinstance(sv, list):
            contribs = np.asarray(sv[1])[0]
        else:
            arr = np.asarray(sv)
            contribs = arr[0, :, 1] if arr.ndim == 3 else arr[0]
    except Exception:
        pass

    # 2. Fallback: native XGBoost TreeSHAP (exact) or linear model coefficients
    if contribs is None:
        if hasattr(model, "get_booster"):
            import xgboost as xgb

            dmat = xgb.DMatrix(X_trans)
            contribs = model.get_booster().predict(dmat, pred_contribs=True)[0][:-1]
        elif hasattr(model, "coef_"):
            contribs = model.coef_[0] * X_trans[0]
        else:
            return []

    pairs = sorted(zip(clean_names, contribs), key=lambda x: abs(float(x[1])), reverse=True)[:top_k]
    return [
        {
            "feature": name,
            "shap_impact": round(float(val), 4),
            "direction": "increases_risk" if float(val) > 0 else "decreases_risk",
        }
        for name, val in pairs
    ]


@app.get("/health")
def health():
    _, meta = load_artifacts()
    return {"status": "ok", "model": meta["best_model"]}


@app.get("/model-info")
def model_info():
    _, meta = load_artifacts()
    return {
        "best_model": meta["best_model"],
        "optimal_threshold": meta["optimal_threshold"],
        "cost_ratio_fn_to_fp": f"{meta['cost_fn']}:{meta['cost_fp']}",
        "metrics": meta["metrics"],
    }


@app.post("/predict")
def predict(application: LoanApplication):
    pipeline, meta = load_artifacts()

    row = application.model_dump()
    row["loan_percent_income"] = round(row["loan_amnt"] / row["person_income"], 4)
    row["income_to_loan"] = round(row["person_income"] / row["loan_amnt"], 2)

    cols = meta["cat_cols"] + meta["num_cols"]
    input_df = pd.DataFrame([row])[cols]

    prob = float(pipeline.predict_proba(input_df)[0, 1])
    threshold = float(meta["optimal_threshold"])
    decision = "REJECT" if prob >= threshold else "APPROVE"

    if prob < threshold * 0.6:
        risk_tier = "LOW"
    elif prob < threshold:
        risk_tier = "MEDIUM"
    else:
        risk_tier = "HIGH"

    return {
        "default_probability": round(prob, 4),
        "threshold_used": threshold,
        "decision": decision,
        "risk_tier": risk_tier,
        "top_risk_factors": compute_shap_factors(pipeline, input_df, top_k=5),
    }
