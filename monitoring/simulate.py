"""Simule 3 lots de production (~200 dossiers chacun) envoyés à l'API /predict.

Chaque scénario a son propre journal : logs/monitoring/<scénario>.jsonl (écrit par l'API elle-même).
L'API est démarrée en processus (TestClient : même code, mêmes contrôles au démarrage, mêmes validations
Pydantic) pour pouvoir diriger chaque lot vers son journal sans serveur à relancer. Modèle servi : le champion
versionné `models/champion/` (défaut, identique sur toutes les plateformes) ou le registre (`--registry`).

Usage : python -m monitoring.simulate [--scenarios normal drift_important drift_unimportant] [-n 200] [--registry]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # exécution directe : python monitoring/simulate.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from app import create_app  # noqa: E402
from credit_xai import config  # noqa: E402
from credit_xai.data import FEATURES, load_credit, split  # noqa: E402
from monitoring.common import LOG_DIR, SCENARIOS, champion_model_args, make_batch  # noqa: E402

INT_FIELDS = {"duration", "installment_commitment", "residence_since", "age", "existing_credits", "num_dependents"}


def to_payload(row) -> dict:
    return {k: (v if isinstance(v, str) else int(v) if k in INT_FIELDS else float(v)) for k, v in row.items()}


def simulate(
    scenarios: list[str] | None = None,
    n: int | None = None,
    tracking_uri: str | None = None,
    model_uri: str | None = None,
    log_dir: Path = LOG_DIR,
    champion_dir: str | Path | None = config.CHAMPION_DIR,
) -> dict[str, Path]:
    X, y = load_credit()
    X_test = split(X[FEATURES], y).X_test
    model_args = champion_model_args(champion_dir) or {"model_uri": model_uri}
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for scenario in scenarios or list(SCENARIOS):
        batch = make_batch(scenario, X_test)
        if n is not None:
            batch = batch.head(n)
        path = log_dir / f"{scenario}.jsonl"
        path.unlink(missing_ok=True)  # un journal propre par scénario
        app = create_app(**model_args, tracking_uri=tracking_uri, log_path=str(path), llm_enabled=False)
        with TestClient(app) as client:
            for _, row in batch.iterrows():
                r = client.post("/predict", json=to_payload(row))
                r.raise_for_status()
        paths[scenario] = path
        print(f"{scenario:<18} {len(batch)} dossiers → {path}")
    meta = {"scenarios": SCENARIOS, "model": model_args.get("model_uri") or config.MODEL_URI}
    (log_dir / "scenarios.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return paths


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS))
    ap.add_argument("-n", type=int, default=None, help="nombre de dossiers par lot (défaut : 200, tout le test)")
    ap.add_argument("--registry", action="store_true", help="servir models:/credit-risk@champion du registre")
    a = ap.parse_args()
    simulate(a.scenarios, a.n, model_uri=config.MODEL_URI, champion_dir=None if a.registry else config.CHAMPION_DIR)
