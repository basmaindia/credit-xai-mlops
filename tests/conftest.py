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
