import time
import numpy as np
from fastapi.testclient import TestClient
from app.main import app

payload = {
    "transaction_id": "tx_bench_001",
    "user_id": "u_0042",
    "merchant_id": "m_012",
    "device_id": "d_0421",
    "timestamp": "2025-02-20T03:15:00Z",
    "amount": 745.20,
    "tx_count_1h": 4,
    "tx_count_24h": 9,
    "tx_count_7d": 18,
}

with TestClient(app) as client:
    for _ in range(10):
        client.post("/predict", json=payload)

    latencies = []
    for _ in range(200):
        t0 = time.perf_counter()
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        latencies.append((time.perf_counter() - t0) * 1000.0)

print(f"Average Latency: {np.mean(latencies):.2f} ms")
print(f"95th Percentile Latency: {np.percentile(latencies, 95):.2f} ms")