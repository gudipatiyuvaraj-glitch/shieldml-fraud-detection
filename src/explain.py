from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from src.features import FEATURE_COLUMNS


def _positive_class_shap(explainer: shap.TreeExplainer, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        return np.asarray(sv[1])
    sv = np.asarray(sv)
    if sv.ndim == 3:
        return sv[:, :, 1]
    return sv


def _positive_base_value(explainer: shap.TreeExplainer) -> float:
    ev = explainer.expected_value
    if isinstance(ev, (list, np.ndarray)):
        ev = np.asarray(ev).ravel()
        return float(ev[1] if len(ev) > 1 else ev[0])
    return float(ev)


class EnsembleTreeExplainer:
    def __init__(self, models: dict, weights: list[float] | None = None):
        self.names = list(models.keys())
        self.explainers = {
            name: shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
            for name, model in models.items()
        }
        w = np.array(weights if weights is not None else [1.0] * len(self.names), dtype=float)
        self.weights = w / w.sum()

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        total = np.zeros((len(X), X.shape[1]), dtype=float)
        for name, weight in zip(self.names, self.weights):
            total += weight * _positive_class_shap(self.explainers[name], X)
        return total

    def base_value(self) -> float:
        return float(
            sum(
                w * _positive_base_value(self.explainers[n])
                for n, w in zip(self.names, self.weights)
            )
        )

    def explain_single(self, X_row: pd.DataFrame) -> dict[str, float]:
        sv = self.shap_values(X_row)[0]
        return {col: round(float(val), 5) for col, val in zip(FEATURE_COLUMNS, sv)}


def save_shap_charts(
    ensemble_explainer: EnsembleTreeExplainer,
    X_sample: pd.DataFrame,
    y_prob: np.ndarray,
    output_dir: Path,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    sv = ensemble_explainer.shap_values(X_sample)
    base = ensemble_explainer.base_value()

    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(mean_abs)
    plt.figure(figsize=(8, 5))
    plt.barh(np.array(FEATURE_COLUMNS)[order], mean_abs[order], color="#1f4e79")
    plt.xlabel("Mean |SHAP value|")
    plt.title("ShieldML Global Feature Importance (TreeExplainer Ensemble)")
    plt.tight_layout()
    plt.savefig(output_dir / "shap_global_importance.png", dpi=150)
    plt.close()

    idx_sorted = np.argsort(y_prob)
    chosen = [int(idx_sorted[-1]), int(idx_sorted[len(idx_sorted) // 2]), int(idx_sorted[0])]

    for i, idx in enumerate(chosen, start=1):
        exp = shap.Explanation(
            values=sv[idx],
            base_values=base,
            data=X_sample.iloc[idx].to_numpy(),
            feature_names=FEATURE_COLUMNS,
        )
        plt.figure(figsize=(8, 5))
        shap.plots.waterfall(exp, show=False)
        plt.title(f"Local Waterfall #{i} (Pred Prob = {y_prob[idx]:.3f})")
        plt.tight_layout()
        plt.savefig(output_dir / f"shap_waterfall_{i}.png", dpi=150)
        plt.close()