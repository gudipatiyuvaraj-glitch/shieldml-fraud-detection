# Model Card: ShieldML Fraud Detection Ensemble

## Model Details
- **Architecture**: Calibrated Soft-Voting Ensemble (RandomForestClassifier + XGBClassifier + LGBMClassifier) with isotonic calibration (CalibratedClassifierCV).
- **Thresholding**: Selected strictly on the chronological validation split by maximizing F2-score (prioritizing recall for high-cost fraud misses).
- **Explainability**: shap.TreeExplainer weighted across base tree models for global importance and per-transaction local explanations.

## Intended Use
Real-time scoring of card/payment transactions in under 50ms with human-readable SHAP attributions for fraud operations and compliance teams.

## Data Limitations
- Trained on time-ordered transaction records; unseen merchants or devices fall back to global training statistics.
- Real-time serving assumes tx_count_1h, tx_count_24h, and tx_count_7d are supplied by an upstream streaming counter.

## Known Failure Modes & Bias Notes
- **Cold-Start Transactions**: New users/devices with zero history rely more heavily on amount and hour-of-day signals.
- **Concept Drift**: Fraud patterns evolve rapidly; periodic retraining on recent labeled chargebacks is required.
- **Merchant/Device Frequency Bias**: Rare legitimate devices or unusual high-value purchases at new merchants may experience elevated false-positive rates.