"""Exporte le modèle champion (pyfunc modèle + explainer) dans un dossier autonome, servable sans base MLflow.

Utilisé par l'étape de construction du Dockerfile : l'image finale ne contient que ce dossier, pas mlflow.db.
Sortie : <dst>/model/ (MLmodel, code, pipeline.pkl, explainer.pkl, config.json) + <dst>/registry_info.json
Usage  : python scripts/export_model.py --dst model_store
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mlflow  # noqa: E402

from credit_xai import config  # noqa: E402
from credit_xai.service import resolve_version  # noqa: E402


def export(dst: str | Path, tracking_uri: str | None = None, model_uri: str | None = None) -> Path:
    mlflow.set_tracking_uri(tracking_uri or config.TRACKING_URI)
    uri = model_uri or config.MODEL_URI
    mv = resolve_version(mlflow.MlflowClient(), uri)
    if mv is None:
        raise ValueError(f"URI de registre attendue (models:/nom@alias ou models:/nom/version) : {uri}")
    dst = Path(dst)
    if (dst / "model").exists():
        shutil.rmtree(dst / "model")
    dst.mkdir(parents=True, exist_ok=True)
    # version précise (et non l'alias) : l'export est figé même si l'alias bouge ensuite
    (dst / "model").mkdir()
    mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{mv.name}/{mv.version}", dst_path=str(dst / "model"))
    info = {
        "name": mv.name,
        "source_uri": uri,
        "version": str(mv.version),
        "run_id": mv.run_id,
        "tags": dict(mv.tags),
        "exported_at": datetime.now(UTC).isoformat(),
    }
    (dst / "registry_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{uri} → {dst / 'model'} (v{mv.version}, run {mv.run_id[:8]})")
    return dst


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default=str(ROOT / "model_store"))
    ap.add_argument("--model-uri", default=None)
    a = ap.parse_args()
    export(a.dst, model_uri=a.model_uri)
