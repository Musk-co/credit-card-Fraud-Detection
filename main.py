"""FastAPI service for loading and querying the exported fraud model."""

from contextlib import asynccontextmanager
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from preprocessing import API_INPUT_COLUMNS, FEATURE_COLUMNS, RAW_FEATURE_COLUMNS, build_features


MODEL_PATH = Path(__file__).with_name("fraud_model.joblib")
SCHEMA_VERSION = 1


def load_model_bundle(model_path: Path) -> dict[str, Any]:
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model artifact not found: {model_path}. Export fraud_model.joblib from Colab first."
        )

    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict):
        raise ValueError("Model artifact must be a dictionary exported by the Colab code.")
    if bundle.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported model artifact schema version.")

    model = bundle.get("model")
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError("Artifact 'model' must provide predict_proba().")
    if list(getattr(model, "classes_", [])) != [0, 1]:
        raise ValueError("Artifact model must be trained with binary labels 0 and 1.")
    if bundle.get("raw_feature_columns") != list(RAW_FEATURE_COLUMNS):
        raise ValueError(
            "Artifact raw input columns do not match preprocessing.py. "
            "Correct the Colab preprocessing and export the model again."
        )
    if bundle.get("feature_columns") != list(FEATURE_COLUMNS):
        raise ValueError(
            "Artifact feature columns or order do not match preprocessing.py. "
            "Correct the Colab preprocessing and export the model again."
        )

    threshold = bundle.get("threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Artifact threshold must be a finite number from 0 to 1.")

    return bundle


def get_risk_category(risk_score: float) -> str:
    if risk_score < 25:
        return "Low Risk"
    if risk_score < 60:
        return "Medium Risk"
    if risk_score < 85:
        return "High Risk"
    return "Critical Risk"


def create_app(model_path: Path = MODEL_PATH) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model_bundle = load_model_bundle(Path(model_path))
        yield

    app = FastAPI(
        title="Credit Card Fraud Review API",
        description="A model estimate for review, not a confirmed fraud determination.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5500",
            "http://127.0.0.1:5500",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        loaded = getattr(app.state, "model_bundle", None) is not None
        return {
            "status": "ok" if loaded else "not_ready",
            "model_loaded": loaded,
        }

    @app.post("/predict")
    def predict(payload: dict[str, Any]) -> dict[str, Any]:
        bundle = getattr(app.state, "model_bundle", None)
        if bundle is None:
            raise HTTPException(status_code=503, detail="Model is not loaded.")

        missing = [name for name in API_INPUT_COLUMNS if name not in payload]
        extra = sorted(set(payload) - set(API_INPUT_COLUMNS))
        if missing or extra:
            details = []
            if missing:
                details.append("Missing required fields: " + ", ".join(missing))
            if extra:
                details.append("Unexpected fields: " + ", ".join(extra))
            raise HTTPException(status_code=422, detail="; ".join(details))

        for name in API_INPUT_COLUMNS:
            value = payload[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise HTTPException(
                    status_code=422,
                    detail=f"'{name}' must be a finite number.",
                )
            try:
                finite = math.isfinite(float(value))
            except (OverflowError, ValueError):
                finite = False
            if not finite:
                raise HTTPException(
                    status_code=422,
                    detail=f"'{name}' must be a finite number.",
                )
            payload[name] = float(value)

        try:
            model_input = build_features(pd.DataFrame([payload])).loc[
                :, bundle["feature_columns"]
            ]
        except (TypeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        probabilities = bundle["model"].predict_proba(model_input)
        if probabilities.ndim != 2 or probabilities.shape[1] < 2:
            raise ValueError("Loaded model did not return two-class probabilities.")
        probability = float(probabilities[0, 1])
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Loaded model returned an invalid probability.")

        risk_score = round(probability * 100, 2)
        threshold = float(bundle["threshold"])
        flagged = probability >= threshold
        return {
            "fraud_probability": round(probability, 6),
            "risk_score": risk_score,
            "risk_category": get_risk_category(risk_score),
            "model_decision": (
                "Flag for review" if flagged else "Below review threshold"
            ),
            "decision_threshold": threshold,
            "disclaimer": (
                "This is a model estimate for review, not a confirmed fraud determination."
            ),
        }

    return app


app = create_app()
