from collections import deque
from contextlib import asynccontextmanager
import json
from pathlib import Path
import time
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

ARTIFACTS_DIR = Path("artifacts")


class TransactionRequest(BaseModel):
    transaction_id: str = Field(..., examples=["tx_0000123"])
    user_id: str = Field(..., examples=["u_0102"])
    merchant_id: str = Field(..., examples=["m_015"])
    device_id: str = Field(..., examples=["d_1020"])
    timestamp: str = Field(..., examples=["2025-02-15T02:14:00Z"])
    amount: float = Field(..., ge=0.0, examples=[680.50])
    tx_count_1h: float = Field(0.0, ge=0.0)
    tx_count_24h: float = Field(0.0, ge=0.0)
    tx_count_7d: float = Field(0.0, ge=0.0)


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud: bool
    threshold: float
    latency_ms: float
    shap_explanation: dict[str, float]


state = {
    "model": None,
    "feature_engineer": None,
    "explainer": None,
    "threshold": 0.5,
    "total_predictions": 0,
    "recent_latencies_ms": deque(maxlen=100),
    "recent_fraud_flags": deque(maxlen=100),
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load(ARTIFACTS_DIR / "champion_model.joblib")
    state["feature_engineer"] = joblib.load(ARTIFACTS_DIR / "feature_engineer.joblib")
    state["explainer"] = joblib.load(ARTIFACTS_DIR / "tree_explainer.joblib")
    with open(ARTIFACTS_DIR / "metadata.json") as f:
        meta = json.load(f)
    state["threshold"] = float(meta["threshold"])
    yield


app = FastAPI(title="ShieldML Fraud Detection API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state["model"] is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(tx: TransactionRequest):
    t0 = time.perf_counter()

    X = state["feature_engineer"].transform_single(tx.model_dump())
    prob = float(state["model"].predict_proba(X)[0, 1])
    is_fraud = prob >= state["threshold"]
    shap_dict = state["explainer"].explain_single(X)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    state["total_predictions"] += 1
    state["recent_latencies_ms"].append(latency_ms)
    state["recent_fraud_flags"].append(int(is_fraud))

    return PredictionResponse(
        transaction_id=tx.transaction_id,
        fraud_probability=round(prob, 6),
        is_fraud=is_fraud,
        threshold=round(state["threshold"], 5),
        latency_ms=round(latency_ms, 3),
        shap_explanation=shap_dict,
    )


@app.get("/metrics")
def metrics():
    lats = list(state["recent_latencies_ms"])
    frauds = list(state["recent_fraud_flags"])
    return {
        "prediction_count": state["total_predictions"],
        "avg_latency_ms_last_100": round(sum(lats) / len(lats), 3) if lats else 0.0,
        "fraud_rate_last_100": round(sum(frauds) / len(frauds), 4) if frauds else 0.0,
    }