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


def explanation_sensitivity(pipeline, explainer, X: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Pour chaque variable f, effet de la perturbation drift_unimportant appliquée à f, mesuré avec les métriques
    du monitoring : PSI de l'entrée f, PSI SHAP (largeur δ) maximal sur toutes les variables, et importance de f
    (mean|SHAP| de la référence). Mesuré, pas supposé : une variable rare dans la référence (≥ 3 crédits) peut
    peser une fois décalée, et le modèle change d'une plateforme à l'autre."""
    from credit_xai.data import CATEGORICAL as CAT
    from credit_xai.drift import SHAP_MIN_WIDTH, psi_frame
    from credit_xai.explain import shap_values

    ref_shap, _ = shap_values(pipeline, explainer, reference)
    rows = {}
    for f in FEATURES:
        batch = make_batch("drift_unimportant", X, unimportant=f, reference=reference)
        moved, _ = shap_values(pipeline, explainer, batch)
        rows[f] = {
            "psi_input": float(psi_frame(reference[[f]], batch[[f]], CAT).iloc[0]),
            "max_psi_shap": float(psi_frame(ref_shap, moved, min_width=SHAP_MIN_WIDTH).max()),
            "importance": float(ref_shap[f].abs().mean()),
        }
    return pd.DataFrame(rows).T.sort_values("importance")


def pick_unimportant(pipeline, explainer, X: pd.DataFrame, reference: pd.DataFrame) -> tuple[str, bool]:
    """Variable du scénario drift_unimportant : la moins importante parmi celles dont la dérive simulée est nette
    sur l'entrée (PSI > 0,25) sans déplacer matériellement aucune explication (PSI SHAP max < 0,1) → (f, True).
    Champion v4 : existing_credits. Si aucune ne convient sur ce modèle : celle dont la dérive bouge le moins
    les SHAP → (f, False), et le scénario ne peut plus promettre des explications stables."""
    from credit_xai.drift import PSI_DRIFT, PSI_STABLE

    s = explanation_sensitivity(pipeline, explainer, X, reference)
    ok = s[(s["psi_input"] > PSI_DRIFT) & (s["max_psi_shap"] < PSI_STABLE)]
    if len(ok):
        return str(ok.index[0]), True
    return str(s.loc[s["psi_input"] > PSI_DRIFT, "max_psi_shap"].idxmin()), False


def least_sensitive_feature(pipeline, explainer, X: pd.DataFrame, reference: pd.DataFrame) -> str:
    return pick_unimportant(pipeline, explainer, X, reference)[0]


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
