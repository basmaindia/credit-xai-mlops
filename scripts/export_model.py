"""Exporte le modèle champion (pyfunc modèle + explainer) dans un dossier autonome, servable sans base MLflow.

Sortie : <dst>/model/ (MLmodel, code, pipeline.pkl, explainer.pkl, config.json), <dst>/registry_info.json
(version, run_id, model_id, tags, métriques clés) et <dst>/monitoring/ (références entrées + SHAP du train).
Usages :
  python scripts/export_model.py                      → models/champion/ (champion versionné dans le dépôt)
  python scripts/export_model.py --dst /model_store   → étape de construction du Dockerfile
"""
from __future__ import annotations

import argparse
import json
import ntpath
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
from monitoring.common import logged_model_id  # noqa: E402


def make_portable(model_dir: Path) -> None:
    r"""MLflow 3.18 (models-from-code) écrit dans MLmodel le chemin ABSOLU du fichier de code
    (`model_code_path: C:\...\serving_model.py`) et le recharge via os.path.basename : sous Linux, basename ne
    coupe pas sur « \ » → fichier introuvable. Le fichier est copié à la racine du modèle : on n'en garde que le
    nom, ce qui rend le modèle exporté chargeable sur toutes les plateformes."""
    mlmodel = model_dir / "MLmodel"
    lines = mlmodel.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        key, sep, value = line.partition("model_code_path:")
        if sep and not key.strip():
            name = ntpath.basename(value.strip())  # coupe sur / et \
            if not (model_dir / name).exists():
                raise FileNotFoundError(f"Code du modèle absent de l'export : {model_dir / name}")
            lines[i] = f"{key}model_code_path: {name}"
    mlmodel.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export(dst: str | Path, tracking_uri: str | None = None, model_uri: str | None = None) -> Path:
    mlflow.set_tracking_uri(tracking_uri or config.TRACKING_URI)
    uri = model_uri or config.MODEL_URI
    mv = resolve_version(mlflow.MlflowClient(), uri)
    if mv is None:
        raise ValueError(f"URI de registre attendue (models:/nom@alias ou models:/nom/version) : {uri}")
    dst = Path(dst)
    for sub in ("model", "monitoring"):
        if (dst / sub).exists():
            shutil.rmtree(dst / sub)
    dst.mkdir(parents=True, exist_ok=True)
    # version précise (et non l'alias) : l'export est figé même si l'alias bouge ensuite
    (dst / "model").mkdir()
    mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{mv.name}/{mv.version}", dst_path=str(dst / "model"))
    shutil.rmtree(dst / "model" / "__pycache__", ignore_errors=True)
    make_portable(dst / "model")
    client = mlflow.MlflowClient()
    for name in ("inputs_reference.parquet", "shap_reference.parquet", "reference_meta.json"):
        mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path=f"monitoring/{name}",
                                            dst_path=str(dst / "monitoring"))
    metrics = client.get_run(mv.run_id).data.metrics
    info = {
        "name": mv.name,
        "source_uri": uri,
        "version": str(mv.version),
        "run_id": mv.run_id,
        "model_id": logged_model_id(client, mv.run_id, getattr(mv, "model_id", None)),
        "tags": {k: v for k, v in mv.tags.items() if not k.startswith("last_monitoring")},  # figés uniquement
        "metrics": {k: metrics[k] for k in sorted(metrics) if k.startswith(("cv_", "test_"))},
        "exported_at": datetime.now(UTC).isoformat(),
    }
    (dst / "registry_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{uri} → {dst / 'model'} (v{mv.version}, run {mv.run_id[:8]})")
    return dst


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default=str(config.CHAMPION_DIR))
    ap.add_argument("--model-uri", default=None)
    a = ap.parse_args()
    export(a.dst, model_uri=a.model_uri)
