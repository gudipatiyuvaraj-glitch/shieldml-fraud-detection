# ShieldML — Real-Time Financial Fraud Detection System

Production-grade fraud detection ML pipeline featuring leakage-free feature engineering, SMOTE & cost-sensitive learning, Optuna-tuned ensembles, F2 threshold optimization, TreeExplainer SHAP explanations, MLflow Model Registry, and a sub-50ms FastAPI service.

## Architecture
Raw Transactions -> Time-Based Split (70/15/15) -> Leakage-Free Feature Pipeline -> SMOTE + Cost-Sensitive RF/XGB/LGBM -> Calibrated Soft-Voting Ensemble + F2 Threshold -> MLflow Registry -> FastAPI /predict (<50ms + TreeExplainer SHAP) + /metrics

## Setup & Run

    py -3.12 -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    pytest -v
    python -m src.train
    python -m scripts.benchmark_latency
    uvicorn app.main:app --host 0.0.0.0 --port 8000