from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_model_info():
    res = client.get("/model-info")
    assert res.status_code == 200
    body = res.json()
    assert "best_model" in body
    assert "optimal_threshold" in body


def test_predict_valid_application():
    payload = {
        "person_age": 29,
        "person_income": 75000,
        "person_home_ownership": "MORTGAGE",
        "person_emp_length": 5.0,
        "loan_intent": "HOMEIMPROVEMENT",
        "loan_grade": "B",
        "loan_amnt": 10000,
        "loan_int_rate": 10.5,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 6,
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert 0.0 <= body["default_probability"] <= 1.0
    assert body["decision"] in {"APPROVE", "REJECT"}
    assert body["risk_tier"] in {"LOW", "MEDIUM", "HIGH"}
    assert len(body["top_risk_factors"]) == 5


def test_predict_rejects_invalid_age():
    payload = {
        "person_age": 12,
        "person_income": 50000,
        "person_home_ownership": "RENT",
        "loan_intent": "PERSONAL",
        "loan_grade": "C",
        "loan_amnt": 5000,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 2,
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 422
