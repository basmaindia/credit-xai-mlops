"""Outils communs au monitoring : scénarios, référence du champion (MLflow), lecture des journaux."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from credit_xai import config
from credit_xai.data import FEATURES, normalize

LOG_DIR = config.LOG_DIR / "monitoring"
REPORT_DIR = config.ROOT / "monitoring" / "reports"
MONITORING_EXPERIMENT = "credit-risk-monitoring"

# Scénarios simulés à partir du jeu de test (200 dossiers jamais vus à l'entraînement), graine fixe.
SCENARIOS = {
    "normal": "Lot de production sans dérive : les 200 dossiers du jeu de test, tels quels.",
    "drift_important": "Dérive d'une variable importante : durée des crédits allongée de 12 mois "
                       "(duration, 2e variable par importance SHAP).",
    "drift_unimportant": "Dérive d'une variable peu importante : 70 % des dossiers déclarent au moins 3 crédits "
                         "dans la banque (existing_credits, dernière variable par importance SHAP).",
}
IMPORTANT_FEATURE = "duration"
UNIMPORTANT_FEATURE = "existing_credits"


def make_batch(scenario: str, X_test: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    b = X_test.copy()
    if scenario == "normal":
        return b
    if scenario == "drift_important":
        b[IMPORTANT_FEATURE] = b[IMPORTANT_FEATURE] + 12
        return b
    if scenario == "drift_unimportant":
        hit = rng.random(len(b)) < 0.7
        b[UNIMPORTANT_FEATURE] = np.where(hit, np.maximum(b[UNIMPORTANT_FEATURE], 2) + 1, b[UNIMPORTANT_FEATURE])
        return b
    raise ValueError(f"Scénario inconnu : {scenario}")


@dataclass
class Reference:
    model_name: str
    model_version: str
    run_id: str
    model_id: str | None
    inputs: pd.DataFrame
    shap: pd.DataFrame


def load_reference(tracking_uri: str | None = None, model_uri: str | None = None) -> Reference:
    """Référence de monitoring (entrées + SHAP du train) consignée dans le run du modèle champion."""
    mlflow.set_tracking_uri(tracking_uri or config.TRACKING_URI)
    client = mlflow.MlflowClient()
    name, alias = (model_uri or config.MODEL_URI).removeprefix("models:/").split("@")
    mv = client.get_model_version_by_alias(name, alias)

    def art(path: str) -> pd.DataFrame:
        return pd.read_parquet(mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path=path))

    # MLflow 3.18 : ModelVersion.model_id peut être vide → retrouver le LoggedModel pyfunc par son run source
    model_id = getattr(mv, "model_id", None)
    if not model_id:
        found = mlflow.search_logged_models(
            experiment_ids=[client.get_run(mv.run_id).info.experiment_id],
            filter_string=f"source_run_id = '{mv.run_id}' AND name = 'credit_risk'", output_format="list"
        )
        model_id = found[0].model_id if found else None

    return Reference(
        model_name=name,
        model_version=str(mv.version),
        run_id=mv.run_id,
        model_id=model_id,
        inputs=normalize(art("monitoring/inputs_reference.parquet")),
        shap=art("monitoring/shap_reference.parquet")[FEATURES],
    )


def read_log(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Journal JSONL de l'API → (entrées, SHAP, métadonnées par prédiction)."""
    records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    inputs = normalize(pd.DataFrame([r["inputs"] for r in records]))
    shap_df = pd.DataFrame([r["shap"] for r in records])[FEATURES]
    meta = pd.DataFrame([{k: r[k] for k in ("timestamp", "prediction_id", "model_version", "run_id",
                                              "probability", "decision", "latency_ms")} for r in records])
    return inputs, shap_df, meta
