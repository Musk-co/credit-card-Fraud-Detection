import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from main import SCHEMA_VERSION, create_app
from preprocessing import API_INPUT_COLUMNS, FEATURE_COLUMNS, RAW_FEATURE_COLUMNS, build_features


class SyntheticProbabilityModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, features):
        assert list(features.columns) == list(FEATURE_COLUMNS)
        return np.tile([0.25, 0.75], (len(features), 1))


def make_payload():
    return {
        name: (25.5 if name == "amount" else 3600 if name == "time_value" else 0)
        for name in API_INPUT_COLUMNS
    }


def write_synthetic_artifact(path):
    joblib.dump(
        {
            "schema_version": SCHEMA_VERSION,
            "model": SyntheticProbabilityModel(),
            "feature_columns": list(FEATURE_COLUMNS),
            "raw_feature_columns": list(RAW_FEATURE_COLUMNS),
            "threshold": 0.5,
        },
        path,
    )


def test_synthetic_transaction_returns_review_estimate(tmp_path):
    artifact = tmp_path / "synthetic_model.joblib"
    write_synthetic_artifact(artifact)
    app = create_app(artifact)

    with TestClient(app) as client:
        health = client.get("/health")
        response = client.post("/predict", json=make_payload())

    assert health.status_code == 200
    assert health.json() == {"status": "ok", "model_loaded": True}
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert 0 <= body["risk_score"] <= 100
    assert body["risk_category"] in {
        "Low Risk",
        "Medium Risk",
        "High Risk",
        "Critical Risk",
    }
    assert body["model_decision"] in {
        "Flag for review",
        "Below review threshold",
    }
    assert "not a confirmed fraud determination" in body["disclaimer"]


def test_predict_rejects_missing_model_feature(tmp_path):
    artifact = tmp_path / "synthetic_model.joblib"
    write_synthetic_artifact(artifact)
    payload = make_payload()
    payload.pop("v28")

    with TestClient(create_app(artifact)) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert "v28" in response.json()["detail"]


def test_time_value_stays_raw_and_metadata_is_ignored():
    raw = pd.DataFrame(
        [
            {
                **make_payload(),
                "id": 123,
                "test_date": "2026-01-01",
                "ip_address": "example",
                "is_fraud": 0,
            }
        ]
    )
    features = build_features(raw)

    assert list(features.drop(columns=["is_fraud"]).columns) == list(FEATURE_COLUMNS)
    assert features.loc[0, "is_fraud"] == 0
    assert features.loc[0, "time_value"] == 3600
    assert "Time" not in features.columns
    assert "id" not in features.columns
