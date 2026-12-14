from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED_COLS = [
    "transaction_id",
    "user_id",
    "merchant_id",
    "device_id",
    "timestamp",
    "amount",
    "is_fraud",
]


def generate_synthetic_transactions(
    n_rows: int = 40000, fraud_rate: float = 0.015, seed: int = 42
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
    deltas = rng.exponential(scale=130, size=n_rows).cumsum()
    timestamps = start + pd.to_timedelta(deltas, unit="s")

    n_users = 1200
    n_merchants = 120
    n_devices = 1600

    user_ids = rng.integers(1, n_users + 1, size=n_rows)
    merchant_ids = rng.integers(1, n_merchants + 1, size=n_rows)
    device_ids = (user_ids * 10 + rng.integers(0, 2, size=n_rows)) % n_devices

    merchant_base = rng.lognormal(mean=3.5, sigma=0.6, size=n_merchants + 1)
    amounts = rng.gamma(shape=2.0, scale=merchant_base[merchant_ids] / 2.0)

    hours = pd.Series(timestamps).dt.hour.to_numpy()
    night_risk = ((hours >= 0) & (hours <= 5)).astype(float) * 1.5
    high_amt_risk = (amounts > np.percentile(amounts, 92)).astype(float) * 2.2
    rare_device_flag = (rng.random(n_rows) < 0.04).astype(float) * 2.0
    device_ids = np.where(rare_device_flag > 0, rng.integers(9000, 9999, size=n_rows), device_ids)

    logits = -5.6 + night_risk + high_amt_risk + rare_device_flag + rng.normal(0, 0.7, n_rows)
    probs = 1 / (1 + np.exp(-logits))
    is_fraud = (probs > np.quantile(probs, 1 - fraud_rate)).astype(int)

    df = pd.DataFrame(
        {
            "transaction_id": [f"tx_{i:07d}" for i in range(n_rows)],
            "user_id": [f"u_{u:04d}" for u in user_ids],
            "merchant_id": [f"m_{m:03d}" for m in merchant_ids],
            "device_id": [f"d_{d:04d}" for d in device_ids],
            "timestamp": timestamps,
            "amount": np.round(amounts, 2),
            "is_fraud": is_fraud,
        }
    )
    return df.sort_values("timestamp").reset_index(drop=True)


def load_and_validate(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        df = generate_synthetic_transactions()
        df.to_csv(path, index=False)
    else:
        df = pd.read_csv(path)

    missing = set(REQUIRED_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def time_based_split(
    df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.sort_values("timestamp").reset_index(drop=True)
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy()