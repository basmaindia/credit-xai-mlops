"""Service de prédiction : charge UNE fois le pyfunc champion (modèle + explainer), vérifie, prédit, journalise."""
from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import mlflow
import numpy as np
import pandas as pd
import shap

from credit_xai.data import FEATURES
from credit_xai.pyfunc_model import logit, shap_columns
from credit_xai.schema import EXAMPLE_APPLICATION, FEATURE_LABELS

MATCH_TOL = 1e-3  # |base + Σ SHAP − logit(proba)| (proba en float32)


def resolve_version(client: mlflow.MlflowClient, model_uri: str):
    """ModelVersion du registre pour models:/nom@alias ou models:/nom/version (None sinon)."""
    m = re.fullmatch(r"models:/([^/@]+)@(.+)", model_uri)
    if m:
        return client.get_model_version_by_alias(m.group(1), m.group(2))
    m = re.fullmatch(r"models:/([^/@]+)/(\d+)", model_uri)
    if m:
        return client.get_model_version(m.group(1), m.group(2))
    return None


def load_registry_info(path: str | Path) -> SimpleNamespace:
    """Infos du registre figées à l'export (scripts/export_model.py) : version, run_id, tags.

    Permet de servir un modèle exporté (image Docker) sans base MLflow, avec les mêmes contrôles qu'avec le registre.
    """
    info = json.loads(Path(path).read_text(encoding="utf-8"))
    return SimpleNamespace(version=info["version"], run_id=info["run_id"], tags=info.get("tags", {}))


def logged_model_id(client: mlflow.MlflowClient, run_id: str, model_id: str | None = None) -> str | None:
    """MLflow 3.18 : ModelVersion.model_id peut être vide → retrouver le LoggedModel pyfunc par son run source."""
    if model_id:
        return model_id
    found = mlflow.search_logged_models(
        experiment_ids=[client.get_run(run_id).info.experiment_id],
        filter_string=f"source_run_id = '{run_id}' AND name = 'credit_risk'", output_format="list"
    )
    return found[0].model_id if found else None


class PredictionLogger:
    """Journal JSONL des prédictions (une ligne par prédiction), lu par monitoring/."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


class CreditRiskService:
    """`model_uri` : `models:/credit-risk@champion` (registre MLflow) ou dossier d'un modèle exporté ; dans ce cas
    `registry_info` (ou la variable MODEL_REGISTRY_INFO) pointe vers le registry_info.json écrit à l'export."""

    def __init__(self, model_uri: str, tracking_uri: str, registry_info: str | None = None) -> None:
        self.model_uri = model_uri
        from_registry = model_uri.startswith("models:/")
        if from_registry:
            mlflow.set_tracking_uri(tracking_uri)
        self.model = mlflow.pyfunc.load_model(model_uri)
        self.inner = self.model.unwrap_python_model()
        self.threshold = float(self.inner.threshold)
        info_path = registry_info or os.getenv("MODEL_REGISTRY_INFO")
        if from_registry:
            mv = resolve_version(mlflow.MlflowClient(), model_uri)
        else:
            mv = load_registry_info(info_path) if info_path else None
        self.model_version = str(mv.version) if mv is not None else "inconnue"
        self.run_id = self.model.metadata.run_id or (mv.run_id if mv is not None else "inconnu")
        self.checks = self._verify(mv)
        self.model_explainer_match = all(self.checks.values())

    def _verify(self, mv) -> dict[str, bool]:
        """Correspondance modèle / explainer / registre + préchauffage par une prédiction factice."""
        warm = self.predict(EXAMPLE_APPLICATION)  # préchauffage (premier appel plus lent)
        total = warm["base_value"] + sum(warm["shap_values"].values())
        checks = {
            "explainer_is_tree_explainer": isinstance(self.inner.explainer, shap.TreeExplainer),
            # l'explainer embarqué explique bien le classifieur embarqué : base + Σ SHAP = logit(proba)
            "warmup_additivity": bool(abs(total - float(logit(np.array(warm["probability"])))) < MATCH_TOL),
            "shap_features_match_model_inputs": list(warm["shap_values"]) == FEATURES,
        }
        if mv is not None:
            checks["registry_run_id_match"] = mv.run_id == self.run_id
            checks["registry_version_tag_match"] = mv.tags.get("model_version") == str(mv.version)
            checks["registry_threshold_tag_match"] = (
                "threshold" in mv.tags and abs(float(mv.tags["threshold"]) - self.threshold) < 1e-6
            )
        return checks

    def predict(self, application: dict) -> dict:
        X = pd.DataFrame([application])[FEATURES]
        num = X.select_dtypes("number").columns
        X[num] = X[num].astype("float64")  # signature MLflow : numériques en double
        out = self.model.predict(X).iloc[0]
        shap_vals = {k: float(v) for k, v in shap_columns(out.to_frame().T).iloc[0].items()}
        top3 = [
            {
                "feature": f["feature"],
                "label": FEATURE_LABELS.get(f["feature"], f["feature"]),
                "value": f["value"],
                "contribution": f["shap"],
                "effect": f["effect"],
            }
            for f in json.loads(out["top3"])
        ]
        return {
            "prediction_id": uuid.uuid4().hex,
            "probability": float(out["probability"]),
            "decision": str(out["decision_label"]),
            "threshold": float(out["threshold"]),
            "base_value": float(out["base_value"]),
            "top3": top3,
            "shap_values": shap_vals,
            "model_version": self.model_version,
            "run_id": self.run_id,
        }

    @staticmethod
    def log_record(application: dict, pred: dict, endpoint: str, latency_ms: float) -> dict:
        return {
            "timestamp": datetime.now(UTC).isoformat(),
            "prediction_id": pred["prediction_id"],
            "endpoint": endpoint,
            "model_version": pred["model_version"],
            "run_id": pred["run_id"],
            "inputs": application,
            "probability": pred["probability"],
            "decision": pred["decision"],
            "threshold": pred["threshold"],
            "base_value": pred["base_value"],
            "shap": pred["shap_values"],
            "latency_ms": round(latency_ms, 2),
        }
