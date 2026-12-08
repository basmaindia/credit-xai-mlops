"""Validation des explications du modèle champion (étape CI) — code de sortie ≠ 0 si un contrôle échoue.

1. Chargement par l'API : contrôles de démarrage du service (TreeExplainer, additivité, variables, registre).
2. Additivité sur le jeu de test : base + Σ SHAP = marge du modèle (log-odds), tolérance 1e-4.
3. Correspondance modèle / explainer : SHAP du pyfunc = SHAP d'un TreeExplainer recréé sur le classifieur embarqué.
4. Top-3 : trié par |SHAP| décroissant, identique au top-3 des SHAP complets, stable (2 appels, ordre des lignes).
5. Dérive : PSI des 3 scénarios avec plancher de bruit → normal stable, drift_important dérive SHAP,
   drift_unimportant dérive des entrées sans dérive des explications.

Modèle validé : le champion versionné models/champion/ (défaut : résultats identiques sur toutes les plateformes)
ou, avec --registry, models:/credit-risk@champion du registre MLflow.

Usage : python scripts/validate_explanations.py [--registry] [--json out.json]   (écrit aussi dans $GITHUB_STEP_SUMMARY)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from credit_xai import config  # noqa: E402
from credit_xai.data import CATEGORICAL, FEATURES, load_credit, split  # noqa: E402
from credit_xai.drift import drift_summary as summarize  # noqa: E402
from credit_xai.drift import noise_floor  # noqa: E402
from credit_xai.explain import additivity_error, make_explainer, model_margin  # noqa: E402
from credit_xai.pyfunc_model import shap_columns  # noqa: E402
from credit_xai.service import CreditRiskService  # noqa: E402
from monitoring.common import SCENARIOS, champion_model_args, load_reference, make_batch  # noqa: E402

SHAP_MATCH_TOL = 1e-6


def _predict(service: CreditRiskService, X: pd.DataFrame) -> pd.DataFrame:
    X = X[FEATURES].copy()
    num = X.select_dtypes("number").columns
    X[num] = X[num].astype("float64")
    return service.model.predict(X)


def run(model_uri: str | None = None, tracking_uri: str | None = None,
        champion_dir: str | Path | None = config.CHAMPION_DIR) -> list[dict]:
    """Valide le champion versionné (défaut, identique sur toutes les plateformes) ou, si champion_dir=None,
    le modèle `model_uri` du registre."""
    model_uri = model_uri or config.MODEL_URI
    tracking_uri = tracking_uri or config.TRACKING_URI
    results: list[dict] = []

    def check(name: str, ok: bool, detail: str) -> None:
        results.append({"check": name, "ok": bool(ok), "detail": detail})

    args = champion_model_args(champion_dir) or {"model_uri": model_uri}
    service = CreditRiskService(args["model_uri"], tracking_uri, registry_info=args.get("registry_info"))
    failed = [k for k, v in service.checks.items() if not v]
    check("Contrôles de démarrage de l'API", not failed,
          f"{len(service.checks)} contrôles (v{service.model_version}, run {service.run_id[:8]})"
          + (f", échecs : {failed}" if failed else ""))

    s = split(*load_credit())
    X = s.X_test[FEATURES]
    pred = _predict(service, X)
    shap_df = shap_columns(pred)[FEATURES]
    shap_df.index = X.index
    base = float(pred["base_value"].iloc[0])
    pipe = service.inner.pipeline

    err = additivity_error(shap_df, base, model_margin(pipe, X))
    check("Additivité SHAP (jeu de test)", err < config.ADDITIVITY_TOL,
          f"max abs(base + Σ SHAP − marge) = {err:.2e} sur {len(X)} dossiers (tolérance {config.ADDITIVITY_TOL:g})")

    fresh = make_explainer(pipe)
    ref_vals = fresh.shap_values(pipe.named_steps["prep"].transform(X))
    gap = float(np.max(np.abs(ref_vals - shap_df.to_numpy())))
    base_gap = abs(float(np.ravel(fresh.expected_value)[0]) - base)
    check("Correspondance modèle / explainer", gap < SHAP_MATCH_TOL and base_gap < SHAP_MATCH_TOL,
          f"écart max SHAP embarqué vs TreeExplainer recréé = {gap:.1e}, écart de base = {base_gap:.1e}")

    tops = [json.loads(t) for t in pred["top3"]]
    sorted_ok = all([abs(f["shap"]) for f in t] == sorted((abs(f["shap"]) for f in t), reverse=True) for t in tops)
    expected = [list(shap_df.loc[i].abs().sort_values(ascending=False, kind="stable").index[:3]) for i in X.index]
    match_ok = all({f["feature"] for f in t} == set(e) for t, e in zip(tops, expected, strict=True))
    again = [json.loads(t) for t in _predict(service, X)["top3"]]
    rev = [json.loads(t) for t in _predict(service, X.iloc[::-1])["top3"]][::-1]
    stable_ok = tops == again == rev
    check("Top-3 trié, cohérent et stable", sorted_ok and match_ok and stable_ok and all(len(t) == 3 for t in tops),
          f"trié : {sorted_ok}, = top-3 des SHAP complets : {match_ok}, stable (2 appels + ordre inversé) : "
          f"{stable_ok}")

    ref = load_reference(tracking_uri, model_uri, champion_dir=champion_dir)
    floor = noise_floor(ref.inputs, ref.shap, len(X), CATEGORICAL)
    expected_status = {"normal": ("stable", "stable"), "drift_important": (None, "dérive"),
                       "drift_unimportant": ("dérive", "stable")}
    for scenario in SCENARIOS:
        batch = make_batch(scenario, s.X_test)[FEATURES]
        cur = shap_columns(_predict(service, batch))[FEATURES]
        r = summarize(ref.inputs, batch.reset_index(drop=True), ref.shap, cur, CATEGORICAL, floor=floor)
        want_in, want_sh = expected_status[scenario]
        ok = (want_in is None or r["status_input"] == want_in) and r["status_shap"] == want_sh
        check(f"Dérive — {scenario}", ok,
              f"PSI entrée max {r['max_psi_input']:.3f} ({r['max_psi_input_feature']}), PSI SHAP max "
              f"{r['max_psi_shap']:.3f} ({r['max_psi_shap_feature']}), seuils {r['alert_threshold_input']:.2f}/"
              f"{r['alert_threshold_shap']:.2f} → entrées {r['status_input']}, SHAP {r['status_shap']}")
    return results


def markdown(results: list[dict]) -> str:
    lines = ["## Validation des explications", "", "| Contrôle | Résultat | Détail |", "|---|---|---|"]
    lines += [f"| {r['check']} | {'✅' if r['ok'] else '❌'} | {r['detail']} |" for r in results]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", action="store_true", help="valider models:/credit-risk@champion du registre")
    ap.add_argument("--model-uri", default=None, help="avec --registry : autre URI du registre")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    results = run(a.model_uri, champion_dir=None if a.registry else config.CHAMPION_DIR)
    md = markdown(results)
    print(md)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(md)
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
