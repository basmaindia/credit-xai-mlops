"""Invariants d'un entraînement (étape CI après `train.py`) — code de sortie ≠ 0 si l'un échoue.

Le modèle réentraîné n'est pas identique d'une plateforme à l'autre (tirages subsample/colsample de XGBoost :
Windows ≠ Linux, voir CLAUDE.md). On n'en vérifie donc que des invariants, valables partout :
1. performance : AUC CV 5 plis moyenne ≥ 0,75 ;
2. additivité SHAP : métrique `shap_additivity_ok` du run + contrôles de démarrage de l'API sur le pyfunc ;
3. correspondance modèle / explainer : SHAP du pyfunc = TreeExplainer recréé sur son classifieur (jeu de test) ;
4. promotion : version enregistrée, décision tracée (tag `promotion`), alias `champion` posé.
Les attentes fines (dérive des 3 scénarios…) se vérifient sur le champion versionné (validate_explanations.py).

Usage : python scripts/check_training.py   (écrit aussi dans $GITHUB_STEP_SUMMARY)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mlflow  # noqa: E402
import numpy as np  # noqa: E402

from credit_xai import config  # noqa: E402
from credit_xai.data import FEATURES, load_credit, split  # noqa: E402
from credit_xai.explain import additivity_error, make_explainer, model_margin, shap_values  # noqa: E402
from credit_xai.service import CreditRiskService  # noqa: E402

MIN_CV_AUC = 0.75


def run(tracking_uri: str | None = None, model_uri: str | None = None) -> list[dict]:
    tracking_uri = tracking_uri or config.TRACKING_URI
    model_uri = model_uri or config.MODEL_URI
    results: list[dict] = []

    def check(name: str, ok: bool, detail: str) -> None:
        results.append({"check": name, "ok": bool(ok), "detail": detail})

    service = CreditRiskService(model_uri, tracking_uri)
    client = mlflow.MlflowClient()
    mv = client.get_model_version_by_alias(config.MODEL_NAME, config.CHAMPION_ALIAS)
    metrics = client.get_run(mv.run_id).data.metrics

    auc = metrics.get("cv_auc_mean", float("nan"))
    check("AUC CV ≥ 0,75", auc >= MIN_CV_AUC,
          f"cv_auc_mean = {auc:.4f} ± {metrics.get('cv_auc_std', float('nan')):.4f} (v{mv.version})")

    s = split(*load_credit())
    X = s.X_test[FEATURES]
    pipe, expl = service.inner.pipeline, service.inner.explainer
    shap_df, base = shap_values(pipe, expl, X)
    err = additivity_error(shap_df, base, model_margin(pipe, X))
    check("Additivité SHAP", metrics.get("shap_additivity_ok") == 1.0 and err < config.ADDITIVITY_TOL
          and service.checks.get("warmup_additivity", False),
          f"métrique du run = {metrics.get('shap_additivity_ok')}, max abs(base + Σ SHAP − marge) = {err:.2e} "
          f"sur le test, préchauffage API : {service.checks.get('warmup_additivity')}")

    fresh = make_explainer(pipe)
    gap = float(np.max(np.abs(fresh.shap_values(pipe.named_steps["prep"].transform(X)) - shap_df.to_numpy())))
    failed = [k for k, v in service.checks.items() if not v]
    check("Correspondance modèle / explainer", gap < 1e-6 and not failed,
          f"écart SHAP embarqué vs TreeExplainer recréé = {gap:.1e} ; contrôles de démarrage : "
          f"{len(service.checks) - len(failed)}/{len(service.checks)}")

    promotion = mv.tags.get("promotion", "")
    run_decision = client.get_run(mv.run_id).data.tags.get("promotion_decision", "")
    check("Promotion tracée", promotion.startswith("promue") and bool(run_decision),
          f"alias {config.CHAMPION_ALIAS} → v{mv.version} ; tag promotion : « {promotion} »")
    return results


def markdown(results: list[dict]) -> str:
    lines = ["## Invariants de l'entraînement (modèle réentraîné en CI)", "",
             "| Contrôle | Résultat | Détail |", "|---|---|---|"]
    lines += [f"| {r['check']} | {'✅' if r['ok'] else '❌'} | {r['detail']} |" for r in results]
    return "\n".join(lines) + "\n"


def main() -> int:
    results = run()
    md = markdown(results)
    print(md)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(md)
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
