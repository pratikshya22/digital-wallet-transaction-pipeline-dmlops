"""
main.py — FastAPI Model Serving API
=====================================
Model-deployment stage of the MLOps pipeline.

Startup loads three artefacts:
  • preprocessor   — the exact scikit-learn ColumnTransformer fitted in the
                     preprocessing stage (guarantees train/serve parity)
  • label_encoder  — maps model output integers back to status strings
  • model          — preferred source is the MLflow Model Registry
                     (``models:/<name>@champion``); falls back to the
                     ``best_model.pkl`` on the shared volume

Endpoints:
  GET  /health        — liveness + whether a model is loaded
  GET  /model/info    — model name, classes, source, registry version
  POST /predict       — single-transaction prediction
  POST /predict/batch — batch prediction

Because the preprocessor uses only standard scikit-learn transformers, the
same pickle that trained the model reproduces features identically here.
"""

import json
import logging
import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import pandas as pd
from fastapi import FastAPI, HTTPException

from api.schemas import (
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    TransactionInput,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("serving")

MODEL_DIR = Path(os.getenv("MODEL_PATH", "/app/models"))
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME",
                                  "digital_wallet_transaction_classifier")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")

RAW_FEATURE_ORDER = [
    "product_amount", "transaction_fee", "cashback", "loyalty_points",
    "payment_method", "device_type", "product_category", "location",
    "day_of_week", "month", "quarter",
]

STATE: dict = {
    "model": None,
    "preprocessor": None,
    "label_encoder": None,
    "model_name": "unknown",
    "model_source": "none",
    "registry_version": None,
    "classes": [],
}


def _load_pickle(path: Path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _load_model():
    """Load the model from the MLflow registry, falling back to local pickle."""
    # 1) MLflow Model Registry (champion alias)
    try:
        import mlflow
        import mlflow.sklearn
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        uri = f"models:/{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}"
        model = mlflow.sklearn.load_model(uri)
        client = mlflow.tracking.MlflowClient()
        mv = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, MODEL_ALIAS)
        STATE["model_source"] = f"mlflow_registry:{uri}"
        STATE["registry_version"] = mv.version
        STATE["model_name"] = REGISTERED_MODEL_NAME
        logger.info("Loaded model from MLflow registry: %s (v%s)", uri, mv.version)
        return model
    except Exception as exc:
        logger.warning("MLflow registry load failed (%s); using local pickle.", exc)

    # 2) Local pickle fallback
    model = _load_pickle(MODEL_DIR / "best_model.pkl")
    STATE["model_source"] = f"local:{MODEL_DIR / 'best_model.pkl'}"
    meta_path = MODEL_DIR / "model_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        STATE["model_name"] = meta.get("best_model_name", "local_model")
        STATE["registry_version"] = meta.get("registry_version")
    logger.info("Loaded model from local pickle: %s", MODEL_DIR / "best_model.pkl")
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        STATE["preprocessor"] = _load_pickle(MODEL_DIR / "preprocessor.pkl")
        STATE["label_encoder"] = _load_pickle(MODEL_DIR / "label_encoder.pkl")
        STATE["classes"] = [str(c) for c in STATE["label_encoder"].classes_]
        STATE["model"] = _load_model()
        logger.info("Serving ready — model=%s classes=%s",
                    STATE["model_name"], STATE["classes"])
    except FileNotFoundError as exc:
        logger.error("Artefacts not found (%s). Run the training pipeline first.", exc)
    except Exception as exc:
        logger.exception("Startup load failed: %s", exc)
    yield
    logger.info("Shutting down serving API")


app = FastAPI(
    title="Digital Wallet Transaction Predictor",
    description="Predicts digital-wallet transaction status "
                "(Successful / Failed / Pending) from transaction features.",
    version="2.0.0",
    lifespan=lifespan,
)


def _predict_frame(df: pd.DataFrame) -> List[dict]:
    if STATE["model"] is None or STATE["preprocessor"] is None:
        raise HTTPException(status_code=503,
                            detail="Model not loaded. Run the training pipeline first.")
    X = STATE["preprocessor"].transform(df[RAW_FEATURE_ORDER])
    preds = STATE["model"].predict(X)
    le = STATE["label_encoder"]
    labels = le.inverse_transform([int(p) for p in preds])

    proba = None
    if hasattr(STATE["model"], "predict_proba"):
        proba = STATE["model"].predict_proba(X)

    out = []
    for i, label in enumerate(labels):
        conf, dist = None, None
        if proba is not None:
            conf = float(proba[i].max())
            dist = {STATE["classes"][j]: float(proba[i][j])
                    for j in range(len(STATE["classes"]))}
        out.append({"predicted_status": str(label),
                    "confidence": conf,
                    "class_probabilities": dist})
    return out


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy" if STATE["model"] is not None else "model_not_loaded",
        model_loaded=STATE["model"] is not None,
        model_name=STATE["model_name"] if STATE["model"] is not None else None,
    )


@app.get("/model/info", response_model=ModelInfoResponse)
async def model_info():
    if STATE["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return ModelInfoResponse(
        model_name=STATE["model_name"],
        model_source=STATE["model_source"],
        registry_version=STATE["registry_version"],
        classes=STATE["classes"],
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(transaction: TransactionInput):
    try:
        df = pd.DataFrame([transaction.model_dump()])
        result = _predict_frame(df)[0]
        return PredictionResponse(model_name=STATE["model_name"], **result)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(transactions: List[TransactionInput]):
    try:
        df = pd.DataFrame([t.model_dump() for t in transactions])
        results = _predict_frame(df)
        return BatchPredictionResponse(
            model_name=STATE["model_name"],
            count=len(results),
            predictions=[PredictionResponse(model_name=STATE["model_name"], **r)
                         for r in results],
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=400, detail=str(exc))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
