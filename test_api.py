"""Basic API tests for loan approval service.

Run with:
    pytest -q
"""

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

VALID_SAMPLE = {
    "no_of_dependents": 2,
    "income_annum": 5000000,
    "loan_amount": 1500000,
    "loan_term": 36,
    "cibil_score": 720,
    "residential_assets_value": 5000000,
    "commercial_assets_value": 2000000,
    "luxury_assets_value": 500000,
    "bank_asset_value": 900000,
    "education": "Graduate",
    "self_employed": "No",
}


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert "status" in body
    assert "model_loaded" in body


def test_predict_single_schema() -> None:
    resp = client.post("/predict", json=VALID_SAMPLE)

    # 200 when model exists, 503 when model is not available yet.
    assert resp.status_code in (200, 503)
    if resp.status_code == 200:
        body = resp.json()
        assert body["prediction"] in ["Approved", "Rejected"]
        assert 0.0 <= body["probability_approved"] <= 1.0


def test_predict_validation_error() -> None:
    invalid = VALID_SAMPLE.copy()
    invalid["cibil_score"] = 9999  # invalid by schema

    resp = client.post("/predict", json=invalid)
    assert resp.status_code == 422


def test_predict_batch_schema() -> None:
    payload = {"items": [VALID_SAMPLE, VALID_SAMPLE]}
    resp = client.post("/predict/batch", json=payload)
    assert resp.status_code in (200, 503)

    if resp.status_code == 200:
        body = resp.json()
        assert isinstance(body, list)
        assert len(body) == 2
