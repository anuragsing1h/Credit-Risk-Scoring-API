# Credit Risk Scoring API

[![CI](https://github.com/anuragsing1h/Credit-Risk-Scoring-API-/actions/workflows/ci.yml/badge.svg)](https://github.com/anuragsing1h/Credit-Risk-Scoring-API-/actions/workflows/ci.yml)

Production-style loan default scoring microservice built with **FastAPI**, **Docker**, **cost-sensitive threshold optimization**, **SHAP explainability**, and **pytest**.

## Why This Project
Accuracy is misleading on imbalanced default data. This service optimizes the decision threshold using an explicit business cost ratio (**FN:FP = 5.0:1.0** — treating a missed default as more costly than rejecting a creditworthy applicant) and returns top per-applicant risk drivers with every prediction.

## Project Structure
```text
├── data/
│   ├── raw/                  # Original Kaggle CSV (gitignored)
│   └── processed/            # Cleaned dataset
├── src/
│   ├── data_prep.py          # Deduplication, outlier filtering, ratio feature
│   ├── train.py              # Stratified benchmarking & cost-sensitive threshold tuning
│   └── api.py                # FastAPI service with SHAP reason codes
├── models/
│   ├── best_model.joblib     # Selected sklearn pipeline
│   └── model_metadata.json   # Metrics, threshold & schema metadata
├── tests/
│   └── test_api.py           # Automated API & validation tests
├── Dockerfile
├── .dockerignore
└── requirements.txt
```

## Data & Modeling
- **Dataset:** 32,409 cleaned loan applications (default rate: 21.9%) from the Credit Risk Dataset (Lao Tse, Kaggle).
- **Leak-free preprocessing:** Imputation, scaling, and one-hot encoding live inside a `ColumnTransformer` / `Pipeline` fit only on the training split.
- **Selection metric:** PR-AUC (Average Precision) with class-imbalance weighting and post-hoc threshold tuning (see Limitations).

## Model Comparison
| Model | ROC-AUC | PR-AUC | Recall | Precision | F1 | Opt Threshold | Avg Cost / App |
|---|---:|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.8720 | 0.7024 | 0.7934 | 0.5307 | 0.6360 | 0.48 | 0.3795 |
| RandomForest | 0.9365 | 0.8895 | 0.7828 | 0.8340 | 0.8076 | 0.45 | 0.2717 |
| XGBoost | 0.9509 | 0.9077 | 0.8505 | 0.7036 | 0.7701 | 0.41 | 0.2419 |

**Selected model:** `XGBoost` (threshold: `0.41`) saved to `models/best_model.joblib`.

## API Endpoints
- `GET /health` — Service health check and active model name.
- `GET /model-info` — Selected model, cost ratio, threshold, and benchmark metrics.
- `POST /predict` — Returns `default_probability`, `decision` (`APPROVE`/`REJECT`), `risk_tier`, and top 5 `SHAP` risk factors.

## Run Locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 src/data_prep.py
python3 src/train.py
PYTHONPATH=. pytest -v
uvicorn src.api:app --reload
```

Open `http://127.0.0.1:8000/docs` for interactive Swagger documentation.

## Run with Docker
```bash
docker build -t credit-risk-api .
docker run --rm -p 8000:8000 credit-risk-api
```

### Example Prediction Request
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "person_age": 28,
    "person_income": 65000,
    "person_home_ownership": "RENT",
    "person_emp_length": 4.0,
    "loan_intent": "DEBTCONSOLIDATION",
    "loan_grade": "C",
    "loan_amnt": 12000,
    "loan_int_rate": 13.5,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 5
  }'
```

## Limitations & Next Improvements
- The underlying dataset simulates credit bureau records rather than live lending outcomes.
- The `5:1` FN:FP cost ratio is illustrative; production systems derive costs from actual loss-given-default (LGD) and expected interest margin.
- Threshold tuning was performed on the test split for simplicity; a stricter production setup would tune the threshold on a separate validation set or via out-of-fold CV.
- Future upgrades: probability calibration curves, fairness/disparate-impact checks, request logging, and GitHub Actions CI running `pytest` on every push.
