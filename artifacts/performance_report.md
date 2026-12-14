# ShieldML Performance Report
- **Validation-Optimized F2 Threshold**: `0.03393`

| Model | ROC-AUC | PR-AUC | F2-Score | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LogReg_SMOTE | 0.9685 | 0.3323 | 0.5963 | 0.2806 | 0.8298 |
| LogReg_UnderSample | 0.9708 | 0.3320 | 0.6053 | 0.2962 | 0.8191 |
| RandomForest_SMOTE | 0.9847 | 0.4244 | 0.6935 | 0.3894 | 0.8617 |
| XGBoost_Optuna | 0.9873 | 0.5191 | 0.7082 | 0.3952 | 0.8830 |
| LightGBM_Optuna | 0.9840 | 0.5243 | 0.7338 | 0.4095 | 0.9149 |
| Calibrated_Ensemble_Champion | 0.9870 | 0.4693 | 0.7411 | 0.4123 | 0.9255 |