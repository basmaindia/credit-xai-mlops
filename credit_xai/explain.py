"""Calculs SHAP : valeurs, contrôle d'additivité, top-k local, importance globale, graphiques."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from credit_xai.config import TOP_K


def _pyplot():
    """matplotlib importé à la demande : l'API (image Docker) n'en a pas besoin, seuls train/rapports tracent."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def make_explainer(pipeline: Pipeline) -> shap.TreeExplainer:
    """TreeExplainer sur le classifieur (mode tree_path_dependent : exact, sans données de fond).

    Les valeurs SHAP sont en log-odds : base + Σ SHAP = marge du modèle.
    """
    return shap.TreeExplainer(pipeline.named_steps["clf"])


def shap_values(pipeline: Pipeline, explainer: shap.TreeExplainer, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Valeurs SHAP (une colonne par variable d'origine) et valeur de base, pour des entrées brutes X."""
    X_enc = pipeline.named_steps["prep"].transform(X)
    values = explainer.shap_values(X_enc)
    base = float(np.ravel(explainer.expected_value)[0])
    return pd.DataFrame(values, columns=X_enc.columns, index=X.index), base


def model_margin(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Marge du modèle (log-odds de défaut)."""
    X_enc = pipeline.named_steps["prep"].transform(X)
    return pipeline.named_steps["clf"].predict(X_enc, output_margin=True)


def additivity_error(shap_df: pd.DataFrame, base: float, margin: np.ndarray) -> float:
    """max |base + Σ SHAP − marge|."""
    return float(np.max(np.abs(base + shap_df.to_numpy().sum(axis=1) - margin)))


def top_k(shap_row: pd.Series, input_row: pd.Series, k: int = TOP_K) -> list[dict[str, Any]]:
    """Top-k facteurs d'une prédiction, triés par |SHAP| décroissant (départage déterministe par nom)."""
    order = sorted(shap_row.index, key=lambda f: (-abs(float(shap_row[f])), f))[:k]
    out = []
    for f in order:
        value = input_row[f]
        out.append(
            {
                "feature": f,
                "value": value if isinstance(value, str) else float(value),
                "shap": float(shap_row[f]),
                "effect": "augmente le risque" if shap_row[f] > 0 else "diminue le risque",
            }
        )
    return out


def global_importance(shap_df: pd.DataFrame) -> pd.Series:
    """Importance globale : |SHAP| moyen par variable, trié décroissant."""
    return shap_df.abs().mean().sort_values(ascending=False).rename("mean_abs_shap")


def plot_summary(shap_df: pd.DataFrame, X_enc: pd.DataFrame, path: str, kind: str = "dot") -> None:
    plt = _pyplot()
    plt.figure()
    shap.summary_plot(shap_df.to_numpy(), X_enc, plot_type=kind, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close("all")


def plot_waterfall(shap_row: pd.Series, base: float, input_row: pd.Series, path: str) -> None:
    plt = _pyplot()
    expl = shap.Explanation(
        values=shap_row.to_numpy(),
        base_values=base,
        data=input_row[shap_row.index].to_numpy(),
        feature_names=list(shap_row.index),
    )
    plt.figure()
    shap.plots.waterfall(expl, max_display=10, show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close("all")
