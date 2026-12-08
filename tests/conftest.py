"""Fixtures partagées : un entraînement complet dans un registre MLflow SQLite temporaire (isolé de mlflow.db)."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """Exécute train.main() dans un registre temporaire ; renvoie le résultat + l'URI de tracking."""
    import mlflow

    import train

    root = tmp_path_factory.mktemp("mlflow")
    tracking_uri = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
    previous = mlflow.get_tracking_uri()
    result = train.main(tracking_uri=tracking_uri, artifact_root=(root / "mlruns").as_uri())
    yield result
    mlflow.set_tracking_uri(previous)


@pytest.fixture(scope="module")
def log_path(tmp_path_factory):
    return tmp_path_factory.mktemp("logs") / "predictions.jsonl"


@pytest.fixture(scope="module")
def client(trained, log_path):
    """API complète (TestClient) sur le registre temporaire ; LLM désactivé (secours uniquement)."""
    from fastapi.testclient import TestClient

    from app import create_app
    from credit_xai import config

    app = create_app(
        model_uri=f"models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS}",
        tracking_uri=trained["tracking_uri"],
        log_path=str(log_path),
        llm_enabled=False,
    )
    with TestClient(app) as c:
        yield c
