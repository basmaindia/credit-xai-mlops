"""Outils communs au monitoring : scénarios, référence du champion (MLflow), lecture des journaux."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from credit_xai import config
from credit_xai.data import CATEGORICAL, FEATURES, normalize
from credit_xai.schema import CreditApplication

LOG_DIR = config.LOG_DIR / "monitoring"
REPORT_DIR = config.ROOT / "monitoring" / "reports"
MONITORING_EXPERIMENT = "credit-risk-monitoring"

# Scénarios simulés à partir du jeu de test (200 dossiers jamais vus à l'entraînement), graine fixe.
SCENARIOS = {
    "normal": "Lot de production sans dérive : les 200 dossiers du jeu de test, tels quels.",
    "drift_important": "Dérive d'une variable importante : durée des crédits allongée de 12 mois "
                       "(duration, 2e variable par importance SHAP).",
    "drift_unimportant": "Dérive d'une variable peu importante : 70 % des dossiers déplacés vers le haut de la "
                         "distribution (numérique) ou vers la modalité la plus rare (catégorielle) de la variable "
                         "dont la contribution SHAP varie le moins (existing_credits pour le champion v4 : au moins "
                         "3 crédits dans la banque).",
}
IMPORTANT_FEATURE = "duration"
# Variable « peu importante » du champion v4 (entraîné sous Windows). Le modèle n'est PAS identique d'une
# plateforme à l'autre (tirages subsample/colsample de XGBoost via la bibliothèque standard C++) : les scénarios
# choisissent donc la variable à partir du modèle surveillé (least_sensitive_feature).
UNIMPORTANT_FEATURE = "existing_credits"


def explanation_sensitivity(pipeline, explainer, X: pd.DataFrame, reference: pd.DataFrame) -> pd.Series:
    """Pour chaque variable : déplacement moyen de l'explication, Σ_variables |ΔSHAP| par dossier (log-odds),
    quand on applique à cette variable la perturbation du scénario drift_unimportant. Mesuré, pas supposé :
    une variable rare dans la référence peut avoir une étendue SHAP faible et pourtant peser une fois décalée."""
    from credit_xai.explain import shap_values

    base, _ = shap_values(pipeline, explainer, X)
    out = {}
    for f in FEATURES:
        moved, _ = shap_values(pipeline, explainer, make_batch("drift_unimportant", X, unimportant=f,
                                                                reference=reference))
        out[f] = float((moved - base).abs().sum(axis=1).mean())
    return pd.Series(out).sort_values()


def least_sensitive_feature(pipeline, explainer, X: pd.DataFrame, reference: pd.DataFrame) -> str:
    """Variable dont la dérive simulée déplace le moins l'explication (existing_credits pour le champion v4)."""
    return str(explanation_sensitivity(pipeline, explainer, X, reference).index[0])


def _upper_bound(feature: str) -> float:
    for m in CreditApplication.model_fields[feature].metadata:
        if getattr(m, "le", None) is not None:
            return float(m.le)
    return np.inf


def make_batch(scenario: str, X_test: pd.DataFrame, seed: int = config.SEED,
               unimportant: str = UNIMPORTANT_FEATURE, reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Lot du scénario. `unimportant` / `reference` (entrées du train) paramètrent drift_unimportant."""
    rng = np.random.default_rng(seed)
    b = X_test.copy()
    if scenario == "normal":
        return b
    if scenario == "drift_important":
        b[IMPORTANT_FEATURE] = b[IMPORTANT_FEATURE] + 12
        return b
    if scenario == "drift_unimportant":
        ref = (reference if reference is not None else X_test)[unimportant]
        hit = rng.random(len(b)) < 0.7
        if unimportant in CATEGORICAL:  # vers la modalité la plus rare de la référence
            rarest = ref.astype(str).value_counts().idxmin()
            b[unimportant] = np.where(hit, rarest, b[unimportant].astype(str))
        else:  # vers le haut : max(x, p75) + max(1, IQR) — pour existing_credits : max(x, 2) + 1
            q25, q75 = ref.quantile([0.25, 0.75])
            shifted = np.minimum(np.maximum(b[unimportant], q75) + max(1.0, float(q75 - q25)),
                                 _upper_bound(unimportant))
            b[unimportant] = np.where(hit, shifted, b[unimportant])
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
