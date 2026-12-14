from datetime import datetime
import math
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

FEATURE_COLUMNS = [
    "amount",
    "log_amount",
    "tx_count_1h",
    "tx_count_24h",
    "tx_count_7d",
    "amount_zscore_merchant",
    "hour_sin",
    "hour_cos",
    "device_freq",
]


def compute_past_velocity(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values("timestamp").copy()
    out["_row_idx"] = np.arange(len(out))

    grouped = out.groupby("user_id", sort=False)
    for label, window in [("1h", "1h"), ("24h", "24h"), ("7d", "7D")]:
        counts = (
            grouped.rolling(window=window, on="timestamp", closed="left")["amount"]
            .count()
            .reset_index(level=0, drop=True)
            .fillna(0.0)
        )
        out[f"tx_count_{label}"] = counts.to_numpy()

    return out.sort_values("_row_idx").drop(columns=["_row_idx"])


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.merchant_stats_: pd.DataFrame | None = None
        self.merchant_mean_: dict[str, float] = {}
        self.merchant_std_: dict[str, float] = {}
        self.global_mean_: float = 0.0
        self.global_std_: float = 1.0
        self.device_freq_: dict[str, float] = {}
        self.default_device_freq_: float = 0.0

    def fit(self, df: pd.DataFrame, y=None):
        stats = df.groupby("merchant_id")["amount"].agg(["mean", "std"]).reset_index()
        stats["std"] = stats["std"].fillna(1.0).replace(0.0, 1.0)
        self.merchant_stats_ = stats.set_index("merchant_id")
        self.merchant_mean_ = self.merchant_stats_["mean"].to_dict()
        self.merchant_std_ = self.merchant_stats_["std"].to_dict()

        self.global_mean_ = float(df["amount"].mean())
        self.global_std_ = float(df["amount"].std() or 1.0)

        freq = df["device_id"].value_counts(normalize=True)
        self.device_freq_ = freq.to_dict()
        self.default_device_freq_ = 1.0 / (len(df) + 1.0)
        return self

    def transform(self, df: pd.DataFrame, with_velocity: bool = True) -> pd.DataFrame:
        out = compute_past_velocity(df) if with_velocity else df.copy()

        ts = pd.to_datetime(out["timestamp"], utc=True)
        hours = ts.dt.hour + ts.dt.minute / 60.0
        out["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
        out["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
        out["log_amount"] = np.log1p(np.maximum(out["amount"], 0.0))

        m_mean = out["merchant_id"].map(self.merchant_mean_).fillna(self.global_mean_)
        m_std = out["merchant_id"].map(self.merchant_std_).fillna(self.global_std_)
        out["amount_zscore_merchant"] = (out["amount"] - m_mean) / m_std

        out["device_freq"] = (
            out["device_id"].map(self.device_freq_).fillna(self.default_device_freq_)
        )
        return out[FEATURE_COLUMNS].astype(np.float32)

    def transform_single(self, tx: dict) -> pd.DataFrame:
        amt = float(tx["amount"])
        log_amt = math.log1p(max(amt, 0.0))
        dt = datetime.fromisoformat(tx["timestamp"].replace("Z", "+00:00"))
        hours = dt.hour + dt.minute / 60.0
        angle = 2.0 * math.pi * hours / 24.0
        m_id = tx["merchant_id"]
        m_mean = self.merchant_mean_.get(m_id, self.global_mean_)
        m_std = self.merchant_std_.get(m_id, self.global_std_)
        z_amt = (amt - m_mean) / m_std
        dev_freq = self.device_freq_.get(tx["device_id"], self.default_device_freq_)

        arr = np.array(
            [[
                amt,
                log_amt,
                float(tx.get("tx_count_1h", 0.0)),
                float(tx.get("tx_count_24h", 0.0)),
                float(tx.get("tx_count_7d", 0.0)),
                z_amt,
                math.sin(angle),
                math.cos(angle),
                dev_freq,
            ]],
            dtype=np.float32,
        )
        return pd.DataFrame(arr, columns=FEATURE_COLUMNS)