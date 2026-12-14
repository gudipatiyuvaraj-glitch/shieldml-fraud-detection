import pandas as pd
from src.data_prep import generate_synthetic_transactions, time_based_split
from src.features import FraudFeatureEngineer, compute_past_velocity


def test_no_temporal_leakage_in_split():
    df = generate_synthetic_transactions(n_rows=500)
    train, val, test = time_based_split(df)
    assert train["timestamp"].max() <= val["timestamp"].min()
    assert val["timestamp"].max() <= test["timestamp"].min()


def test_past_only_velocity():
    df = pd.DataFrame(
        {
            "transaction_id": ["1", "2", "3"],
            "user_id": ["u1", "u1", "u1"],
            "merchant_id": ["m1", "m1", "m1"],
            "device_id": ["d1", "d1", "d1"],
            "timestamp": pd.to_datetime(
                ["2025-01-01T00:00:00Z", "2025-01-01T00:30:00Z", "2025-01-02T05:00:00Z"]
            ),
            "amount": [10.0, 20.0, 30.0],
            "is_fraud": [0, 0, 0],
        }
    )
    out = compute_past_velocity(df)
    assert out["tx_count_1h"].tolist() == [0.0, 1.0, 0.0]
    assert out["tx_count_7d"].tolist() == [0.0, 1.0, 2.0]


def test_feature_engineer_fit_transform():
    df = compute_past_velocity(generate_synthetic_transactions(n_rows=300))
    train, val, _ = time_based_split(df)
    fe = FraudFeatureEngineer().fit(train)
    X_val = fe.transform(val, with_velocity=False)
    assert len(X_val) == len(val)
    assert not X_val.isna().any().any()