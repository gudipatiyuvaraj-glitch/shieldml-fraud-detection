import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data_prep import load_and_validate, time_based_split
from src.explain import EnsembleTreeExplainer, save_shap_charts
from src.features import FraudFeatureEngineer, compute_past_velocity

optuna.logging.set_verbosity(optuna.logging.WARNING)

ARTIFACTS_DIR = Path("artifacts")
PLOTS_DIR = ARTIFACTS_DIR / "plots"
MODEL_NAME = "ShieldML-Fraud-Detector"


def find_best_f2_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    best_thresh, best_f2 = 0.5, -1.0
    for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds):
        denom = 4 * p + r
        f2 = (5 * p * r / denom) if denom > 0 else 0.0
        if f2 > best_f2:
            best_f2 = f2
            best_thresh = float(t)
    return best_thresh, float(best_f2)


def evaluate_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f2_score": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def save_eval_plots(y_true: np.ndarray, y_prob: np.ndarray, threshold: float):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"Ensemble ROC-AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Test ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "roc_curve.png", dpi=150)
    plt.close()

    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(rec, prec, label=f"Ensemble PR-AUC = {pr_auc:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Test Precision-Recall Curve (Threshold={threshold:.3f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "pr_curve.png", dpi=150)
    plt.close()


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("ShieldML_Fraud_Detection")

    raw_df = load_and_validate("data/transactions.csv")
    raw_df = compute_past_velocity(raw_df)

    train_df, val_df, test_df = time_based_split(raw_df)
    fe = FraudFeatureEngineer().fit(train_df)

    X_train = fe.transform(train_df, with_velocity=False)
    y_train = train_df["is_fraud"].to_numpy()
    X_val = fe.transform(val_df, with_velocity=False)
    y_val = val_df["is_fraud"].to_numpy()
    X_test = fe.transform(test_df, with_velocity=False)
    y_test = test_df["is_fraud"].to_numpy()

    joblib.dump(fe, ARTIFACTS_DIR / "feature_engineer.joblib")

    smote = SMOTE(random_state=42, sampling_strategy=0.25)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

    rus = RandomUnderSampler(random_state=42, sampling_strategy=0.25)
    X_train_rus, y_train_rus = rus.fit_resample(X_train, y_train)

    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    with mlflow.start_run(run_name="ShieldML_Champion_Pipeline"):
        mlflow.log_params(
            {
                "train_size": len(X_train),
                "val_size": len(X_val),
                "test_size": len(X_test),
                "train_fraud_rate": round(float(y_train.mean()), 5),
                "scale_pos_weight": round(pos_weight, 2),
            }
        )

        model_rows = []
        for name, (Xt, yt) in [
            ("LogReg_SMOTE", (X_train_smote, y_train_smote)),
            ("LogReg_UnderSample", (X_train_rus, y_train_rus)),
        ]:
            with mlflow.start_run(run_name=name, nested=True):
                lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500))])
                lr.fit(Xt, yt)
                p_val = lr.predict_proba(X_val)[:, 1]
                t_val, _ = find_best_f2_threshold(y_val, p_val)
                m = evaluate_metrics(y_test, lr.predict_proba(X_test)[:, 1], t_val)
                mlflow.log_metrics(m)
                model_rows.append({"model": name, **m})

        with mlflow.start_run(run_name="RandomForest_GridSearch", nested=True):
            rf_grid = GridSearchCV(
                RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
                param_grid={"n_estimators": [40, 60], "max_depth": [6, 8], "min_samples_leaf": [3, 5]},
                scoring="average_precision",
                cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
                n_jobs=-1,
            )
            rf_grid.fit(X_train_smote, y_train_smote)
            best_rf = rf_grid.best_estimator_
            mlflow.log_params({f"rf_{k}": v for k, v in rf_grid.best_params_.items()})
            rf_t, _ = find_best_f2_threshold(y_val, best_rf.predict_proba(X_val)[:, 1])
            rf_m = evaluate_metrics(y_test, best_rf.predict_proba(X_test)[:, 1], rf_t)
            mlflow.log_metrics(rf_m)
            model_rows.append({"model": "RandomForest_SMOTE", **rf_m})

        def xgb_objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 80, 200),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
                "scale_pos_weight": pos_weight,
                "eval_metric": "aucpr",
                "random_state": 42,
                "n_jobs": -1,
            }
            with mlflow.start_run(run_name=f"XGB_trial_{trial.number}", nested=True):
                model = XGBClassifier(**params).fit(X_train, y_train)
                score = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
                mlflow.log_params(params)
                mlflow.log_metric("val_pr_auc", float(score))
                return float(score)

        xgb_study = optuna.create_study(direction="maximize")
        xgb_study.optimize(xgb_objective, n_trials=8)
        best_xgb = XGBClassifier(
            **xgb_study.best_params,
            scale_pos_weight=pos_weight,
            eval_metric="aucpr",
            random_state=42,
            n_jobs=-1,
        ).fit(X_train, y_train)
        xgb_t, _ = find_best_f2_threshold(y_val, best_xgb.predict_proba(X_val)[:, 1])
        model_rows.append(
            {"model": "XGBoost_Optuna", **evaluate_metrics(y_test, best_xgb.predict_proba(X_test)[:, 1], xgb_t)}
        )

        def lgb_objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 80, 200),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
                "class_weight": "balanced",
                "random_state": 42,
                "n_jobs": -1,
                "verbose": -1,
            }
            with mlflow.start_run(run_name=f"LGBM_trial_{trial.number}", nested=True):
                model = LGBMClassifier(**params).fit(X_train, y_train)
                score = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
                mlflow.log_params(params)
                mlflow.log_metric("val_pr_auc", float(score))
                return float(score)

        lgb_study = optuna.create_study(direction="maximize")
        lgb_study.optimize(lgb_objective, n_trials=8)
        best_lgb = LGBMClassifier(
            **lgb_study.best_params,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        ).fit(X_train, y_train)
        lgb_t, _ = find_best_f2_threshold(y_val, best_lgb.predict_proba(X_val)[:, 1])
        model_rows.append(
            {"model": "LightGBM_Optuna", **evaluate_metrics(y_test, best_lgb.predict_proba(X_test)[:, 1], lgb_t)}
        )

        weights = [1.0, 2.0, 2.0]
        voting = VotingClassifier(
            estimators=[("rf", best_rf), ("xgb", best_xgb), ("lgb", best_lgb)],
            voting="soft",
            weights=weights,
        ).fit(X_train, y_train)

        calibrated_ensemble = CalibratedClassifierCV(voting, method="sigmoid", cv="prefit")
        calibrated_ensemble.fit(X_val, y_val)

        val_probs = calibrated_ensemble.predict_proba(X_val)[:, 1]
        best_thresh, val_f2 = find_best_f2_threshold(y_val, val_probs)

        test_probs = calibrated_ensemble.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_metrics(y_test, test_probs, best_thresh)
        assert test_metrics["roc_auc"] > 0.90, f"ROC-AUC {test_metrics['roc_auc']:.4f} <= 0.90"
        model_rows.append({"model": "Calibrated_Ensemble_Champion", **test_metrics})

        mlflow.log_param("optimal_f2_threshold", round(best_thresh, 5))
        mlflow.log_metric("val_f2_score", val_f2)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        save_eval_plots(y_test, test_probs, best_thresh)
        for est in voting.estimators_:
            est.set_params(n_jobs=1)
        best_rf.set_params(n_jobs=1)
        best_xgb.set_params(n_jobs=1)
        best_lgb.set_params(n_jobs=1)
        tree_explainer = EnsembleTreeExplainer(
            {"rf": best_rf, "xgb": best_xgb, "lgb": best_lgb}, weights=weights
        )
        sample_idx = np.random.default_rng(42).choice(
            len(X_test), size=min(400, len(X_test)), replace=False
        )
        save_shap_charts(tree_explainer, X_test.iloc[sample_idx], test_probs[sample_idx], PLOTS_DIR)

        joblib.dump(calibrated_ensemble, ARTIFACTS_DIR / "champion_model.joblib")
        joblib.dump(tree_explainer, ARTIFACTS_DIR / "tree_explainer.joblib")
        with open(ARTIFACTS_DIR / "metadata.json", "w") as f:
            json.dump({"threshold": best_thresh, "test_metrics": test_metrics}, f, indent=2)

        report_lines = [
            "# ShieldML Performance Report",
            f"- **Validation-Optimized F2 Threshold**: `{best_thresh:.5f}`",
            "",
            "| Model | ROC-AUC | PR-AUC | F2-Score | Precision | Recall |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for row in model_rows:
            report_lines.append(
                f"| {row['model']} | {row['roc_auc']:.4f} | {row['pr_auc']:.4f} | "
                f"{row['f2_score']:.4f} | {row['precision']:.4f} | {row['recall']:.4f} |"
            )
        (ARTIFACTS_DIR / "performance_report.md").write_text("\n".join(report_lines), encoding="utf-8")

        mlflow.log_artifacts(str(PLOTS_DIR), artifact_path="plots")
        mlflow.log_artifact(str(ARTIFACTS_DIR / "performance_report.md"))
        mlflow.sklearn.log_model(
            calibrated_ensemble, artifact_path="model", registered_model_name=MODEL_NAME
        )

        client = mlflow.tracking.MlflowClient()
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        latest_version = max(versions, key=lambda v: int(v.version)).version
        client.set_registered_model_alias(MODEL_NAME, "champion", latest_version)

        print("Training complete! Test metrics:", json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()