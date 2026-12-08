"""Figures et chiffres du rapport (rapport/figures/), recalculés depuis le dépôt.

Source : le champion versionné `models/champion/` (pyfunc modèle + TreeExplainer, registry_info.json), les données
German Credit (même découpage, graine 42) et les sorties du monitoring (`monitoring/reports/psi_*.csv`,
`summary.json`, journaux `logs/monitoring/*.jsonl`). Aucun chiffre n'est saisi à la main : tout ce que cite le
rapport est écrit dans rapport/figures/chiffres.json.

Figures (PNG 200 dpi) : architecture.png, calibration.png, shap_global.png, shap_local.png, psi_scenarios.png.
Usage : python scripts/report_figures.py   (le monitoring doit avoir tourné : simulate → evidently → psi_report)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cloudpickle  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow.pyfunc  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter, ScalarFormatter  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve  # noqa: E402

from credit_xai import config  # noqa: E402
from credit_xai.data import FEATURES, load_credit, split  # noqa: E402
from credit_xai.schema import FEATURE_LABELS  # noqa: E402
from monitoring.common import LOG_DIR, REPORT_DIR, SCENARIOS, load_reference, read_log  # noqa: E402

OUT = ROOT / "rapport" / "figures"
MARINE, SARCELLE = "#1F4E79", "#137C78"
GRIS, GRIS_CLAIR, TEXTE = "#7F8C8D", "#E9EEF3", "#1B2631"
DPI = 200
EXAMPLES = [0, 1, 2, 4, 22]  # dossiers d'exemple de l'interface (ui/examples.json)
COST_FN, COST_FP = 5, 1

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": "#B0B7BF", "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": "#4D5656", "ytick.color": "#4D5656", "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.titleweight": "bold", "axes.titlecolor": TEXTE, "axes.labelcolor": TEXTE, "legend.frameon": False,
    "legend.fontsize": 7.5, "savefig.dpi": DPI, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
})


def label(f: str) -> str:
    return FEATURE_LABELS[f].split(" (")[0]


def save(fig, name: str) -> None:
    for ax in fig.axes:  # virgule décimale sur les axes linéaires à graduations automatiques
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")))
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"  {name}")


# --------------------------------------------------------------------------- données et modèle
def load() -> dict:
    X, y = load_credit()
    s = split(X[FEATURES], y)
    model = mlflow.pyfunc.load_model(str(config.CHAMPION_DIR / "model"))
    out = model.predict(s.X_test)
    art = config.CHAMPION_DIR / "model" / "artifacts"
    with open(art / "pipeline.pkl", "rb") as fh:
        pipeline = cloudpickle.load(fh)
    with open(art / "explainer.pkl", "rb") as fh:
        explainer = cloudpickle.load(fh)
    shap_test = out[[f"shap_{f}" for f in FEATURES]].set_axis(FEATURES, axis=1)
    margin = pipeline.predict_proba(s.X_test)[:, 1]
    margin = np.log(margin / (1 - margin))
    return {"X": X, "y": y, "s": s, "out": out, "pipeline": pipeline, "explainer": explainer,
            "shap": shap_test, "base": float(out["base_value"].iloc[0]), "margin": margin,
            "info": json.loads((config.CHAMPION_DIR / "registry_info.json").read_text(encoding="utf-8"))}


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Même définition que train.py : 10 classes de quantiles de la probabilité prédite."""
    bins = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(bins, p, side="right") - 1, 0, n_bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(n_bins) if (idx == b).any()))


# --------------------------------------------------------------------------- 1. architecture
def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(8.0, 3.05))
    ax.set_xlim(-0.8, 100.8)
    ax.set_ylim(0, 38)
    ax.axis("off")
    xai = {"color": SARCELLE, "fill": "#E8F4F3"}

    def node(x, y, w, h, title, lines, color=MARINE, fill="#EEF3F8"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", lw=1.0,
                                    ec=color, fc=fill))
        ax.text(x + w / 2, y + h - 1.5, title, ha="center", va="top", fontsize=7.6, weight="bold", color=color)
        ax.text(x + w / 2, y + h - 4.4, "\n".join(lines), ha="center", va="top", fontsize=6.1, color=TEXTE,
                linespacing=1.3)

    def arrow(x0, y0, x1, y1, text=None, color=GRIS, ls="-", tx=0.0, ty=0.0, ha="center"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.9, color=color,
                                     linestyle=ls))
        if text:
            ax.text((x0 + x1) / 2 + tx, (y0 + y1) / 2 + ty, text, ha=ha, va="center", fontsize=5.9, color=color,
                    style="italic")

    top, h, low, hl = 22.5, 14, 1.0, 13
    node(0, top, 14.5, h, "Données", ["German Credit", "OpenML credit-g", "1 000 dossiers", "18 variables",
                                     "(sans 2 sensibles)"])
    node(17.5, top, 17.5, h, "train.py", ["XGBoost, CV 5 plis", "TreeExplainer", "seuil de coût 0,167",
                                         "additivité SHAP", "promotion XAI"], **xai)
    node(38, top, 19.5, h, "MLflow", ["suivi : métriques, SHAP,", "références monitoring", "registre : pyfunc",
                                     "modèle + explainer", "alias champion"])
    node(60.5, top, 18, h, "API FastAPI", ["/predict : proba,", "décision, top-3 SHAP", "/explain/text",
                                          "/health : 6 contrôles", "journal JSONL"])
    node(82, top, 18, h, "Interfaces", ["Streamlit : formulaire", "issu d'OpenAPI,", "badge VP/FP/VN/FN",
                                       "Swagger (OpenAPI)"])
    for x0, x1 in [(14.8, 17.2), (35.3, 37.7), (57.8, 60.2), (78.8, 81.7)]:
        arrow(x0, top + 7, x1, top + 7)

    node(0, low, 24, hl, "Champion versionné", ["models/champion/ : pyfunc,", "registry_info.json,",
                                                "références SHAP + entrées", "identique Windows / Linux"])
    node(27.5, low, 25, hl, "Monitoring", ["PSI entrées et PSI SHAP (δ = 0,1)", "plancher de bruit (p95 bootstrap)",
                                          "Spearman des importances", "Evidently, run MLflow + tags"], **xai)
    node(56, low, 22.5, hl, "Narrateur LLM", ["Ollama llama3.2", "contrôle de fidélité", "(3 facteurs + sens)",
                                             "repli déterministe"], **xai)
    node(82, low, 18, hl, "CI GitHub Actions", ["ruff, train, invariants,", "pytest, validation des",
                                                "explications, monitoring,", "image Docker"])
    arrow(38.6, top - 0.3, 17, low + hl + 0.3, "export (version figée)", tx=-1.5, ty=1.3, ha="right")
    arrow(41.5, low + hl + 0.3, 41.5, top - 0.3, "métriques + tags", color=SARCELLE, tx=0.8, ha="left")
    arrow(63, top - 0.3, 50.5, low + hl + 0.3, "journal", tx=1.6, ty=-1.4, ha="left")
    arrow(70, top - 0.3, 70, low + hl + 0.3, "/explain/text", tx=0.8, ha="left")
    save(fig, "architecture.png")


# --------------------------------------------------------------------------- 2. calibration
def fig_calibration(d: dict, nums: dict) -> None:
    y = d["s"].y_test.to_numpy()
    p = d["out"]["probability"].to_numpy()
    thr = float(d["out"]["threshold"].iloc[0])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.32})
    bins = np.quantile(p, np.linspace(0, 1, 11))
    idx = np.clip(np.searchsorted(bins, p, side="right") - 1, 0, 9)
    mp = [p[idx == b].mean() for b in range(10)]
    my = [y[idx == b].mean() for b in range(10)]
    a1.plot([0, 1], [0, 1], ls="--", color=GRIS, lw=0.8, label="calibration parfaite")
    a1.plot(mp, my, "-o", color=MARINE, ms=4, lw=1.4, label="champion v4 (test, 10 classes)")
    a1.axvline(thr, color=SARCELLE, lw=0.9, ls=":")
    a1.text(thr + 0.015, 0.62, "seuil 0,167", color=SARCELLE, fontsize=7)
    a1.set(xlim=(0, 1), ylim=(0, 1), xlabel="probabilité de défaut prédite", ylabel="fréquence de défaut observée",
           title="Courbe de fiabilité")
    a1.text(0.97, 0.05, f"Brier {nums['test']['brier']:.3f}\nréférence {nums['test']['brier_baseline']:.3f}\n"
            f"ECE {nums['test']['ece']:.3f}".replace(".", ","), ha="right", va="bottom", fontsize=7.2,
            transform=a1.transAxes, color=TEXTE)
    a1.legend(loc="upper left")
    fpr, tpr, _ = roc_curve(y, p)
    a2.plot([0, 1], [0, 1], ls="--", color=GRIS, lw=0.8)
    a2.plot(fpr, tpr, color=MARINE, lw=1.4, label=f"AUC test {nums['test']['auc']:.3f}".replace(".", ","))
    c = nums["test"]["confusion"]
    op_fpr, op_tpr = c["fp"] / (c["fp"] + c["tn"]), c["tp"] / (c["tp"] + c["fn"])
    a2.plot(op_fpr, op_tpr, "o", color=SARCELLE, ms=6, label=f"seuil 0,167 : rappel {op_tpr:.2f}".replace(".", ","))
    a2.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="taux de faux positifs", ylabel="taux de vrais positifs (rappel)",
           title="Courbe ROC")
    a2.legend(loc="lower right")
    save(fig, "calibration.png")


# --------------------------------------------------------------------------- 3. SHAP global
def fig_shap_global(d: dict, nums: dict) -> None:
    shap_df = d["shap"]
    imp = shap_df.abs().mean().sort_values()
    X_enc = pd.DataFrame(d["pipeline"][0].transform(d["s"].X_test), columns=FEATURES)
    fig = plt.figure(figsize=(7.2, 3.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35], wspace=0.78)
    a1 = fig.add_subplot(gs[0])
    colors = [SARCELLE if i >= len(imp) - 5 else "#9DB4CC" for i in range(len(imp))]
    a1.barh([label(f) for f in imp.index], imp.to_numpy(), color=colors, height=0.68)
    for i, v in enumerate(imp.to_numpy()):
        a1.text(v + 0.008, i, f"{v:.2f}".replace(".", ","), va="center", fontsize=6.2, color="#4D5656")
    a1.set(xlabel="|SHAP| moyen (log-odds)", title="Importance globale (test, n = 200)")
    a1.tick_params(axis="y", labelsize=6.8)
    a1.set_xlim(0, imp.max() * 1.22)

    a2 = fig.add_subplot(gs[1])
    order = list(imp.index[::-1])
    cmap = LinearSegmentedColormap.from_list("ms", [SARCELLE, "#D5DBDB", MARINE])
    rng = np.random.default_rng(0)
    for row, f in enumerate(order):
        vals = shap_df[f].to_numpy()
        col = X_enc[f].to_numpy().astype(float)
        span = col.max() - col.min()
        norm = (col - col.min()) / span if span > 0 else np.full_like(col, 0.5)
        ypos = len(order) - 1 - row + rng.uniform(-0.28, 0.28, len(vals))
        a2.scatter(vals, ypos, c=norm, cmap=cmap, s=5, lw=0, alpha=0.9)
    a2.axvline(0, color=GRIS, lw=0.7)
    a2.set_yticks(range(len(order)), [label(f) for f in order[::-1]], fontsize=6.8)
    a2.set(xlabel="valeur SHAP (log-odds de défaut)", title="Distribution des contributions (beeswarm)")
    sm = plt.cm.ScalarMappable(cmap=cmap)
    cb = fig.colorbar(sm, ax=a2, fraction=0.04, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["faible", "élevée"], fontsize=6.5)
    cb.set_label("valeur de la variable (codée)", fontsize=6.5)
    cb.outline.set_visible(False)
    save(fig, "shap_global.png")
    nums["global_importance"] = {f: round(float(v), 4) for f, v in imp[::-1].items()}


# --------------------------------------------------------------------------- 4. SHAP local
def short(value: str, n: int = 16) -> str:
    return value if len(value) <= n else value[: n - 1] + "…"


def waterfall(ax, shap_row: pd.Series, x_row: pd.Series, base: float, title: str, n_show: int = 7) -> None:
    order = sorted(FEATURES, key=lambda f: -abs(shap_row[f]))
    shown, rest = order[:n_show], order[n_show:]
    items = [(f"{label(f)} = {short(x_row[f]) if isinstance(x_row[f], str) else f'{x_row[f]:g}'}", shap_row[f])
             for f in shown]
    items.append((f"{len(rest)} autres variables", float(shap_row[rest].sum())))
    items = items[::-1]  # le plus fort en haut
    cum = base
    positions = []
    for _, v in items:
        positions.append((cum, v))
        cum += v
    final = cum
    for i, ((_name, v), (left, _)) in enumerate(zip(items, positions, strict=True)):
        color = MARINE if v > 0 else SARCELLE
        ax.barh(i, v, left=left, color=color, height=0.62)
        ax.text(max(left, left + v) + 0.04, i, f"{v:+.2f}".replace(".", ","), va="center", fontsize=6.3,
                color="#4D5656")
    ax.set_yticks(range(len(items)), [n for n, _ in items], fontsize=6.6)
    ax.axvline(base, color=GRIS, lw=0.7, ls="--")
    ax.axvline(final, color=TEXTE, lw=0.8)
    prob = 1 / (1 + np.exp(-final))
    ax.set_title(title, fontsize=8.3)
    ax.set_xlabel("log-odds de défaut", fontsize=7.5)
    ymax = len(items) - 0.4
    right = final > base  # étiquettes écrites vers l'extérieur de l'écart base → f(x), sans chevaucher les lignes
    ax.text(base + (-0.05 if right else 0.05), ymax + 0.25, f"base {base:+.2f}".replace(".", ","),
            ha="right" if right else "left", fontsize=6.3, color=GRIS)
    ax.text(final + (0.05 if right else -0.05), ymax + 0.25,
            f"f(x) = {final:+.2f}\np = {prob:.1%}".replace(".", ",").replace("%", " %"),
            ha="left" if right else "right", fontsize=6.3, color=TEXTE, weight="bold", linespacing=1.1)
    ax.set_ylim(-0.6, ymax + 1.0)
    lo = min(base, final, *(min(left, left + v) for left, v in positions))
    hi = max(base, final, *(max(left, left + v) for left, v in positions))
    ax.set_xlim(lo - (0.25 if right else 0.95), hi + (0.95 if right else 0.45))


def fig_shap_local(d: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw={"wspace": 1.05})
    for ax, i, title in [(axes[0], 2, "Dossier #2 : défaut réel, refusé (vrai positif)"),
                         (axes[1], 22, "Dossier #22 : défaut réel, accordé (faux négatif)")]:
        waterfall(ax, d["shap"].iloc[i], d["s"].X_test.iloc[i], d["base"], title)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=MARINE, label="augmente le risque"),
                        Patch(color=SARCELLE, label="diminue le risque")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.13))
    save(fig, "shap_local.png")


# --------------------------------------------------------------------------- 5. PSI par scénario
def fig_psi(nums: dict) -> None:
    summary = json.loads((REPORT_DIR / "summary.json").read_text(encoding="utf-8"))
    titles = {"normal": "Lot normal", "drift_important": "duration + 12 mois",
              "drift_unimportant": "existing_credits ≥ 3 (70 %)"}
    frames = {s: pd.read_csv(REPORT_DIR / f"psi_{s}.csv").set_index("feature") for s in SCENARIOS}
    order = frames["normal"]["mean_abs_shap_ref"].sort_values(ascending=False).index.tolist()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True, gridspec_kw={"wspace": 0.12})
    y = np.arange(len(order))[::-1]
    for ax, s in zip(axes, SCENARIOS, strict=True):
        df = frames[s].loc[order]
        floor = 1e-3
        ax.barh(y + 0.19, np.maximum(df["psi_input"], floor), height=0.36, color="#9DB4CC", label="PSI entrée")
        ax.barh(y - 0.19, np.maximum(df["psi_shap"], floor), height=0.36, color=MARINE, label="PSI SHAP (δ = 0,1)")
        ax.plot(np.maximum(df["psi_shap_raw"], floor), y - 0.19, "|", color=SARCELLE, ms=6, mew=1.4,
                label="PSI SHAP brut")
        ax.set_xscale("log")
        ax.set_xlim(floor, 10)
        ax.axvline(0.1, color=GRIS, lw=0.7, ls=":")
        ax.axvline(0.25, color="#B03A2E", lw=0.8, ls="--")
        sc = summary["scenarios"][s]
        ax.set_title(f"{titles[s]}\nentrées {sc['status_input']}, SHAP {sc['status_shap']}", fontsize=7.3)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.set_xticks([1e-3, 1e-2, 0.1, 1, 10], ["0,001", "0,01", "0,1", "1", "10"])
    axes[0].set_yticks(y, [label(f) for f in order], fontsize=6.6)
    axes[1].set_xlabel("PSI (échelle log) — tirets : seuil d'alerte 0,25 ; pointillés : 0,1", fontsize=7.2)
    axes[0].legend(loc="lower center", bbox_to_anchor=(1.6, -0.27), ncol=3)
    save(fig, "psi_scenarios.png")
    nums["monitoring"] = {s: {k: summary["scenarios"][s][k] for k in (
        "n", "max_psi_input", "max_psi_input_feature", "max_psi_shap", "max_psi_shap_feature", "max_psi_shap_raw",
        "spearman_importance", "status_input", "status_shap", "status", "alert_threshold_input",
        "alert_threshold_shap", "refusal_rate", "mean_probability")} for s in SCENARIOS}
    nums["monitoring"]["noise_floor_n200"] = summary["scenarios"]["normal"]["noise_floor"]
    cols = ["psi_input", "psi_shap", "psi_shap_raw"]
    nums["monitoring"]["per_feature"] = {s: frames[s][cols].round(3).to_dict("index") for s in SCENARIOS}


def evidently_counts() -> dict:
    from monitoring import _pandas_compat  # noqa: F401  (cale pandas 3 avant evidently)
    from monitoring.evidently_report import build_report, combine

    ref = load_reference()
    reference = combine(ref.inputs, ref.shap)
    out = {}
    for s in SCENARIOS:
        inputs, shap_df, _ = read_log(LOG_DIR / f"{s}.jsonl")
        snap = build_report(reference, combine(inputs, shap_df)).dict()
        count = next(m for m in snap["metrics"] if m["metric_name"].startswith("DriftedColumnsCount"))
        drifted = [m["config"]["column"] for m in snap["metrics"]
                   if m["metric_name"].startswith("ValueDrift") and m["value"] > 0.25]
        out[s] = {"drifted": int(count["value"]["count"]), "columns": 2 * len(FEATURES), "which": drifted}
    return out


# --------------------------------------------------------------------------- chiffres
def numbers(d: dict) -> dict:
    s, out, info = d["s"], d["out"], d["info"]
    y = s.y_test.to_numpy()
    p = out["probability"].to_numpy()
    thr = float(out["threshold"].iloc[0])
    refuse = p >= thr
    tp, fp = int((refuse & (y == 1)).sum()), int((refuse & (y == 0)).sum())
    fn, tn = int((~refuse & (y == 1)).sum()), int((~refuse & (y == 0)).sum())
    half = p >= 0.5
    cost_half = COST_FN * int((~half & (y == 1)).sum()) + COST_FP * int((half & (y == 0)).sum())
    additivity = float(np.abs(d["base"] + d["shap"].sum(axis=1).to_numpy() - d["margin"]).max())
    raw = d["explainer"].shap_values(d["pipeline"][0].transform(s.X_test))
    local = []
    for i in EXAMPLES:
        row = out.iloc[i]
        top = [{"feature": t["feature"], "value": t["value"], "contribution": round(float(t["contribution"]), 3)}
               for t in row["top3"]] if "contribution" in row["top3"][0] else row["top3"]
        actual = bool(y[i] == 1)
        decision = "refus" if row["probability"] >= thr else "accord"
        case = {(True, True): "VP", (True, False): "FP", (False, False): "VN", (False, True): "FN"}[
            (decision == "refus", actual)]
        local.append({"id": i, "actual_default": actual, "probability": round(float(row["probability"]), 4),
                      "decision": decision, "case": case, "top3": top})
    return {
        "source": f"models/champion (v{info['version']}, run {info['run_id']})",
        "data": {"n": len(d["X"]), "default_rate": round(float(d["y"].mean()), 3), "n_train": len(s.X_train),
                 "n_val": len(s.X_val), "n_test": len(s.X_test), "n_features": len(FEATURES)},
        "registry": info["metrics"] | {"tags": info["tags"]},
        "test": {"auc": round(float(roc_auc_score(y, p)), 4), "brier": round(float(brier_score_loss(y, p)), 4),
                 "brier_baseline": round(float(np.mean((y - y.mean()) ** 2)), 4), "ece": round(ece(y, p), 4),
                 "threshold": thr, "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
                 "recall": round(tp / (tp + fn), 3), "precision": round(tp / (tp + fp), 3),
                 "cost": COST_FN * fn + COST_FP * fp, "cost_at_0_5": cost_half,
                 "refusal_rate": round(float(refuse.mean()), 3)},
        "shap": {"base_value": round(d["base"], 4), "additivity_max_error_test": additivity,
                 "embedded_equals_recreated_max_diff": float(np.abs(np.asarray(raw) - d["shap"].to_numpy()).max())},
        "local_examples": local,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Chargement du champion versionné et des données…")
    d = load()
    nums = numbers(d)
    print("Figures :")
    fig_architecture()
    fig_calibration(d, nums)
    fig_shap_global(d, nums)
    fig_shap_local(d)
    fig_psi(nums)
    print("Evidently (colonnes en dérive)…")
    nums["evidently"] = evidently_counts()
    path = OUT / "chiffres.json"
    if path.exists():  # clés écrites par d'autres scripts (ex. narrator_eval de scripts/eval_narrator.py) conservées
        previous = json.loads(path.read_text(encoding="utf-8"))
        nums = {**{k: v for k, v in previous.items() if k not in nums}, **nums}
    path.write_text(json.dumps(nums, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(f"  chiffres.json ({len(json.dumps(nums, default=str))} caractères)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
