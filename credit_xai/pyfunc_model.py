"""Modèle pyfunc unique « credit-risk » : pipeline + TreeExplainer liés par construction.

Le TreeExplainer est sérialisé avec cloudpickle car `shap.Explainer.save/load` est cassé en shap 0.50/0.51
(voir CLAUDE.md, « Bug SHAP documenté »). `predict` renvoie, par ligne : probabilité de défaut, décision au
seuil, valeur de base, valeurs SHAP par variable et top-3 (JSON).
"""
from __future__ import annotations

import json

import cloudpickle
import mlflow
import numpy as np
import pandas as pd

from credit_xai.data import normalize
from credit_xai.explain import shap_values, top_k

SHAP_PREFIX = "shap_"
DECISION_LABELS = {1: "refus", 0: "accord"}


class CreditRiskModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context) -> None:
        with open(context.artifacts["pipeline"], "rb") as f:
            self.pipeline = cloudpickle.load(f)
        with open(context.artifacts["explainer"], "rb") as f:
            self.explainer = cloudpickle.load(f)
        with open(context.artifacts["config"], encoding="utf-8") as f:
            self.config = json.load(f)
        self.threshold = float(self.config["threshold"])
        self.top_k = int(self.config.get("top_k", 3))

    def predict(self, context, model_input: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
        X = normalize(pd.DataFrame(model_input))
        proba = self.pipeline.predict_proba(X)[:, 1]
        shap_df, base = shap_values(self.pipeline, self.explainer, X)
        decision = (proba >= self.threshold).astype(int)
        out = pd.DataFrame(
            {
                "probability": proba.astype("float64"),
                "decision": decision,
                "decision_label": [DECISION_LABELS[int(d)] for d in decision],
                "threshold": self.threshold,
                "base_value": base,
            },
            index=X.index,
        )
        out["top3"] = [
            json.dumps(top_k(shap_df.loc[i], X.loc[i], self.top_k), ensure_ascii=False) for i in X.index
        ]
        shap_cols = shap_df.add_prefix(SHAP_PREFIX).astype("float64")
        return pd.concat([out, shap_cols], axis=1).reset_index(drop=True)


def shap_columns(pred: pd.DataFrame) -> pd.DataFrame:
    """Extrait les valeurs SHAP (colonnes sans préfixe) d'une sortie de `predict`."""
    cols = [c for c in pred.columns if c.startswith(SHAP_PREFIX)]
    return pred[cols].rename(columns=lambda c: c[len(SHAP_PREFIX):])


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))
