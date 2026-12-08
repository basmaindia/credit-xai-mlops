"""Rapport de dérive : PSI par variable sur les entrées et sur les SHAP vs la référence du champion (MLflow).

Entrées : journaux de l'API logs/monitoring/<scénario>.jsonl (monitoring/simulate.py).
Sorties (monitoring/reports/) : psi_<scénario>.csv, summary.json, psi_heatmap.png, importance_shift.png ;
résultats logués dans un run MLflow « monitoring » (expérience credit-risk-monitoring) lié au modèle surveillé.

Usage : python -m monitoring.psi_report [--no-mlflow]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

from credit_xai import config  # noqa: E402
from credit_xai.data import CATEGORICAL  # noqa: E402
from credit_xai.drift import (  # noqa: E402
    NOISE_BOOTSTRAPS,
    NOISE_QUANTILE,
    PSI_DRIFT,
    PSI_STABLE,
    SHAP_MIN_WIDTH,
    SPEARMAN_ALERT,
    STATUS_ORDER,
    drift_summary,
    noise_floor,
    psi_status,
)
from monitoring.common import (  # noqa: E402
    LOG_DIR,
    MONITORING_EXPERIMENT,
    REPORT_DIR,
    SCENARIOS,
    Reference,
    load_reference,
    read_log,
)

# Bleu séquentiel (une teinte, clair → foncé) découpé aux seuils PSI : stable / modéré / dérive
PSI_COLORS = ["#cce3fd", "#6aabf1", "#1757ac"]
TEXT_DARK, TEXT_LIGHT = "#1f1f1f", "#ffffff"


def analyse(ref: Reference, log_dir: Path = LOG_DIR, scenarios: list[str] | None = None) -> dict[str, dict]:
    results = {}
    floors: dict[int, dict] = {}  # plancher de bruit par taille de lot (bootstrap, calculé une fois par taille)
    for scenario in scenarios or list(SCENARIOS):
        path = Path(log_dir) / f"{scenario}.jsonl"
        if not path.exists():
            continue
        inputs, shap_df, meta = read_log(path)
        if len(inputs) not in floors:
            floors[len(inputs)] = noise_floor(ref.inputs, ref.shap, len(inputs), CATEGORICAL)
        res = drift_summary(ref.inputs, inputs, ref.shap, shap_df, CATEGORICAL, floor=floors[len(inputs)])
        res["model_versions_in_log"] = sorted(meta["model_version"].astype(str).unique())
        res["mean_probability"] = float(meta["probability"].mean())
        res["refusal_rate"] = float((meta["decision"] == "refus").mean())
        results[scenario] = res
    return results


def plot_heatmap(results: dict[str, dict], ref: Reference, path: Path) -> None:
    order = ref.shap.abs().mean().sort_values(ascending=False).index
    cmap = ListedColormap(PSI_COLORS)
    norm = BoundaryNorm([0, 1, 2, 3], cmap.N)  # couleur = statut (seuils propres aux entrées / aux SHAP)
    fig, axes = plt.subplots(1, len(results), figsize=(3.2 * len(results) + 1.6, 7.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (scenario, res) in zip(axes, results.items(), strict=True):
        t = res["table"].loc[order, ["psi_input", "psi_shap"]]
        thr = (res["alert_threshold_input"], res["alert_threshold_shap"])
        status = np.array([[STATUS_ORDER[psi_status(v, thr[j])] for j, v in enumerate(row)] for row in t.to_numpy()])
        ax.imshow(status + 0.5, cmap=cmap, norm=norm, aspect="auto")
        for (i, j), v in np.ndenumerate(t.to_numpy()):
            ax.text(j, i, f"{v:.2f}" if v < 10 else f"{v:.0f}", ha="center", va="center", fontsize=8,
                    color=TEXT_LIGHT if status[i, j] == 2 else TEXT_DARK)
        f = res["noise_floor"]
        ax.set_xticks([0, 1], [f"Entrées\nalerte > {thr[0]:.2f}", f"SHAP\nalerte > {thr[1]:.2f}"], fontsize=8)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(order)), order)
        ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)  # espace de 2 px entre cellules
        ax.tick_params(which="both", length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"{scenario} (n = {res['n']})\nstatut : {res['status']} · Spearman "
                     f"{res['spearman_importance']:.2f}\nplancher p95 : entrées {f['input_p95']:.2f}, "
                     f"SHAP {f['shap_p95']:.2f}", fontsize=9, pad=34)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in PSI_COLORS]
    labels = [f"stable (< {PSI_STABLE:g})", "modéré (jusqu'au seuil d'alerte)",
              f"dérive (> max({PSI_DRIFT:g} ; p95 du bruit bootstrap))"]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"PSI par variable vs référence ({ref.model_name} v{ref.model_version}) — variables triées par "
                 "importance SHAP\n"
                 f"PSI SHAP à largeur de classe ≥ {SHAP_MIN_WIDTH:g} log-odds ; plancher = p95 "
                 f"du PSI max sur {NOISE_BOOTSTRAPS} lots tirés de la référence", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_importance_shift(results: dict[str, dict], ref: Reference, path: Path) -> None:
    """Importance globale mean|SHAP| : référence vs chaque lot (un panneau par scénario, même axe)."""
    order = ref.shap.abs().mean().sort_values().index
    fig, axes = plt.subplots(1, len(results), figsize=(3.6 * len(results), 6.2), sharey=True, sharex=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(order))
    for ax, (scenario, res) in zip(axes, results.items(), strict=True):
        t = res["table"].loc[order]
        ax.barh(y + 0.2, t["mean_abs_shap_ref"], height=0.38, color="#b3b3b3", label="référence (train)")
        ax.barh(y - 0.2, t["mean_abs_shap_cur"], height=0.38, color="#2370cd", label="lot courant")
        ax.set_title(f"{scenario} · Spearman {res['spearman_importance']:.2f}", fontsize=9)
        ax.set_yticks(y, order)
        ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("mean |SHAP| (log-odds)")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_outputs(results: dict[str, dict], ref: Reference, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "model": {"name": ref.model_name, "version": ref.model_version, "run_id": ref.run_id},
        "reference": {"source": "train du run champion", "n": len(ref.inputs)},
        "thresholds": {"psi_stable": PSI_STABLE, "psi_drift": PSI_DRIFT, "shap_min_width_log_odds": SHAP_MIN_WIDTH,
                       "spearman_alert": SPEARMAN_ALERT, "noise_bootstraps": NOISE_BOOTSTRAPS,
                       "noise_quantile": NOISE_QUANTILE,
                       "alert_rule": "dérive si PSI > max(psi_drift, p95 du PSI max bootstrap)"},
        "scenarios": {},
    }
    for scenario, res in results.items():
        res["table"].round(4).rename_axis("feature").to_csv(out_dir / f"psi_{scenario}.csv")
        summary["scenarios"][scenario] = {k: v for k, v in res.items() if k != "table"} | {
            "description": SCENARIOS.get(scenario, "")
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_heatmap(results, ref, out_dir / "psi_heatmap.png")
    plot_importance_shift(results, ref, out_dir / "importance_shift.png")
    return summary


def log_to_mlflow(results: dict[str, dict], ref: Reference, out_dir: Path, tracking_uri: str | None = None) -> str:
    """Run « monitoring » lié au modèle surveillé. Les métriques sont aussi rattachées au LoggedModel, et les tags
    `last_monitoring_*` posés sur la version du registre, quand ce modèle est bien présent dans ce suivi MLflow."""
    mlflow.set_tracking_uri(tracking_uri or config.TRACKING_URI)
    client = mlflow.MlflowClient()
    mlflow.set_experiment(MONITORING_EXPERIMENT)
    with mlflow.start_run(run_name=f"monitoring-v{ref.model_version}") as run:
        mlflow.set_tags({
            "run_type": "monitoring",
            "monitored_model_name": ref.model_name,
            "monitored_model_version": ref.model_version,
            "monitored_run_id": ref.run_id,
            "reference": f"train du run champion (monitoring/*.parquet), source {ref.source}",
            **{f"status_{s}": r["status"] for s, r in results.items()},
        })
        mlflow.log_params({"psi_bins": 10, "psi_stable": PSI_STABLE, "psi_drift": PSI_DRIFT,
                           "shap_min_width": SHAP_MIN_WIDTH, "spearman_alert": SPEARMAN_ALERT,
                           "noise_bootstraps": NOISE_BOOTSTRAPS, "noise_quantile": NOISE_QUANTILE,
                           "alert_rule": "PSI > max(psi_drift, p95 bootstrap)", "scenarios": ",".join(results)})
        metrics = {}
        for s, r in results.items():
            metrics |= {f"{s}_max_psi_input": r["max_psi_input"], f"{s}_max_psi_shap": r["max_psi_shap"],
                        f"{s}_max_psi_shap_raw": r["max_psi_shap_raw"], f"{s}_spearman": r["spearman_importance"],
                        f"{s}_n": r["n"], f"{s}_refusal_rate": r["refusal_rate"],
                        f"{s}_noise_floor_input_p95": r["noise_floor"]["input_p95"],
                        f"{s}_noise_floor_shap_p95": r["noise_floor"]["shap_p95"],
                        f"{s}_alert_threshold_input": r["alert_threshold_input"],
                        f"{s}_alert_threshold_shap": r["alert_threshold_shap"]}
            for feat, row in r["table"].iterrows():
                metrics[f"{s}_psi_input_{feat}"] = row["psi_input"]
                metrics[f"{s}_psi_shap_{feat}"] = row["psi_shap"]
        mlflow.log_metrics(metrics)
        if _logged_model_exists(client, ref.model_id):  # MLflow 3 : métriques résumées sur le LoggedModel
            for s, r in results.items():
                for k in ("max_psi_input", "max_psi_shap", "spearman_importance"):
                    mlflow.log_metric(f"monitoring_{s}_{k}", r[k], model_id=ref.model_id)
        mlflow.log_artifacts(str(out_dir), "monitoring_report")
        if _registry_version_matches(client, ref):
            client.set_model_version_tag(ref.model_name, ref.model_version, "last_monitoring_run", run.info.run_id)
            client.set_model_version_tag(ref.model_name, ref.model_version, "last_monitoring_status",
                                         json.dumps({s: r["status"] for s, r in results.items()}, ensure_ascii=False))
        return run.info.run_id


def _logged_model_exists(client: mlflow.MlflowClient, model_id: str | None) -> bool:
    if not model_id:
        return False
    try:
        client.get_logged_model(model_id)
        return True
    except Exception:
        return False


def _registry_version_matches(client: mlflow.MlflowClient, ref: Reference) -> bool:
    """La version du registre est-elle bien le modèle surveillé (même run) ? Faux dans un registre de test."""
    try:
        return client.get_model_version(ref.model_name, ref.model_version).run_id == ref.run_id
    except Exception:
        return False


def main(tracking_uri: str | None = None, log_dir: Path = LOG_DIR, out_dir: Path = REPORT_DIR,
         use_mlflow: bool = True, champion_dir: str | Path | None = config.CHAMPION_DIR) -> dict:
    ref = load_reference(tracking_uri, champion_dir=champion_dir)
    results = analyse(ref, log_dir)
    if not results:
        raise SystemExit(f"Aucun journal de scénario dans {log_dir} : lancez d'abord python -m monitoring.simulate")
    summary = write_outputs(results, ref, Path(out_dir))
    if use_mlflow:
        summary["mlflow_run_id"] = log_to_mlflow(results, ref, Path(out_dir), tracking_uri)
    summary["results"] = results
    return summary


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--registry", action="store_true", help="référence du champion du registre MLflow")
    a = ap.parse_args()
    s = main(use_mlflow=not a.no_mlflow, champion_dir=None if a.registry else config.CHAMPION_DIR)
    print(f"Modèle surveillé : {s['model']['name']} v{s['model']['version']} (run {s['model']['run_id'][:8]})")
    rows = []
    for name, r in s["results"].items():
        t = r["table"]
        rows.append({"scénario": name, "n": r["n"],
                     "PSI entrée max": f"{r['max_psi_input']:.3f} ({r['max_psi_input_feature']})",
                     "PSI SHAP max": f"{r['max_psi_shap']:.3f} ({r['max_psi_shap_feature']})",
                     "PSI SHAP brut max": f"{r['max_psi_shap_raw']:.3f}",
                     "Spearman": f"{r['spearman_importance']:.3f}",
                     "plancher p95 entrées/SHAP":
                         f"{r['noise_floor']['input_p95']:.3f}/{r['noise_floor']['shap_p95']:.3f}",
                     "seuil d'alerte": f"{r['alert_threshold_input']:.2f}/{r['alert_threshold_shap']:.2f}",
                     "statut entrées/SHAP/global": f"{r['status_input']}/{r['status_shap']}/{r['status']}",
                     "taux de refus": f"{r['refusal_rate']:.0%}"})
        _ = t
    print(pd.DataFrame(rows).to_string(index=False))
    if "mlflow_run_id" in s:
        print("Run MLflow monitoring :", s["mlflow_run_id"])
