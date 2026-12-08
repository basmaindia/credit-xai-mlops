"""Rapports Evidently HTML (entrées + valeurs SHAP) : référence du champion vs chaque lot simulé.

Les valeurs SHAP sont ajoutées comme colonnes numériques préfixées `shap_` : Evidently suit ainsi la dérive des
entrées et celle des explications dans le même rapport. Méthode de dérive par colonne : PSI (seuil 0,25),
comme notre rapport maison — sur les déciles d'Evidently, donc sans la largeur minimale des SHAP (PSI brut).

Sortie : monitoring/reports/evidently_<scénario>.html
Usage  : python -m monitoring.evidently_report [--scenarios ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from credit_xai import config  # noqa: E402
from credit_xai.data import CATEGORICAL, FEATURES, NUMERIC  # noqa: E402
from credit_xai.drift import PSI_DRIFT  # noqa: E402
from monitoring import _pandas_compat  # noqa: E402, F401  (cale pandas 3 avant tout import d'evidently)
from monitoring.common import LOG_DIR, REPORT_DIR, SCENARIOS, load_reference, read_log  # noqa: E402

SHAP_COLUMNS = [f"shap_{f}" for f in FEATURES]


def combine(inputs: pd.DataFrame, shap_df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([inputs[FEATURES].reset_index(drop=True),
                      shap_df[FEATURES].add_prefix("shap_").reset_index(drop=True)], axis=1)


def build_report(reference: pd.DataFrame, current: pd.DataFrame):
    # import paresseux : la cale pandas 3 (importée en tête de module) est déjà appliquée
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(numerical_columns=NUMERIC + SHAP_COLUMNS, categorical_columns=CATEGORICAL)
    ref_ds = Dataset.from_pandas(reference, data_definition=definition)
    cur_ds = Dataset.from_pandas(current, data_definition=definition)
    report = Report([DataDriftPreset(method="psi", threshold=PSI_DRIFT)])
    return report.run(reference_data=ref_ds, current_data=cur_ds)


def main(tracking_uri: str | None = None, log_dir: Path = LOG_DIR, out_dir: Path = REPORT_DIR,
         scenarios: list[str] | None = None, champion_dir: str | Path | None = config.CHAMPION_DIR) -> dict[str, Path]:
    ref = load_reference(tracking_uri, champion_dir=champion_dir)
    reference = combine(ref.inputs, ref.shap)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for scenario in scenarios or list(SCENARIOS):
        log = Path(log_dir) / f"{scenario}.jsonl"
        if not log.exists():
            continue
        inputs, shap_df, _ = read_log(log)
        snapshot = build_report(reference, combine(inputs, shap_df))
        path = out_dir / f"evidently_{scenario}.html"
        snapshot.save_html(str(path))
        paths[scenario] = path
        print(f"{scenario:<18} → {path} ({path.stat().st_size / 1e6:.1f} Mo)")
    return paths


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS))
    ap.add_argument("--registry", action="store_true", help="référence du champion du registre MLflow")
    a = ap.parse_args()
    main(scenarios=a.scenarios, champion_dir=None if a.registry else config.CHAMPION_DIR)
