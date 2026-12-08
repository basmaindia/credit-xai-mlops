"""Export du champion (image Docker, models/champion/), validation des explications et invariants
d'entraînement (étapes CI)."""
from __future__ import annotations

import json

from credit_xai import config

MODEL_URI = f"models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS}"


def test_exported_model_is_served_without_mlflow_db(trained, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from app import create_app
    from credit_xai.schema import EXAMPLE_APPLICATION
    from scripts.export_model import export

    dst = export(tmp_path / "store", tracking_uri=trained["tracking_uri"], model_uri=MODEL_URI)
    info = json.loads((dst / "registry_info.json").read_text(encoding="utf-8"))
    assert info["version"] == str(trained["model_version"]) and info["run_id"] == trained["run_id"]
    assert (dst / "model" / "MLmodel").exists()

    missing_db = tmp_path / "absent" / "mlflow.db"
    app = create_app(model_uri=str(dst / "model"), tracking_uri=f"sqlite:///{missing_db.as_posix()}",
                     log_path=str(tmp_path / "pred.jsonl"), llm_enabled=False)
    monkeypatch.setenv("MODEL_REGISTRY_INFO", str(dst / "registry_info.json"))
    with TestClient(app) as c:
        health = c.get("/health").json()
        pred = c.post("/predict", json=EXAMPLE_APPLICATION).json()
    assert health["model_explainer_match"] and health["model_version"] == info["version"]
    assert {"registry_run_id_match", "registry_version_tag_match", "registry_threshold_tag_match"} <= set(
        health["checks"])
    assert len(pred["top3"]) == 3
    assert not missing_db.exists()  # aucune base MLflow créée ni requise


def test_validate_explanations_passes():
    """Validation complète sur le champion versionné (mêmes résultats sur toutes les plateformes)."""
    from scripts.validate_explanations import markdown, run

    results = run()
    assert [r for r in results if not r["ok"]] == []
    names = {r["check"].split(" (")[0] for r in results}
    assert {"Additivité SHAP", "Correspondance modèle / explainer", "Top-3 trié, cohérent et stable",
            "Dérive — normal", "Dérive — drift_important", "Dérive — drift_unimportant"} <= names
    assert markdown(results).count("✅") == len(results)


def test_training_invariants(trained):
    """Le modèle réentraîné (différent selon la plateforme) respecte les invariants vérifiés en CI."""
    from scripts.check_training import markdown, run

    results = run(trained["tracking_uri"], MODEL_URI)
    assert [r for r in results if not r["ok"]] == []
    assert {r["check"] for r in results} == {"AUC CV ≥ 0,75", "Additivité SHAP", "Correspondance modèle / explainer",
                                           "Promotion tracée"}
    assert markdown(results).count("✅") == 4
