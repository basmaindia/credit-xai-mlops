"""Monitoring : PSI, statuts, scénarios de dérive et chaîne simulation → rapport → MLflow."""
from __future__ import annotations

import json
import os
import warnings

import mlflow
import numpy as np
import pandas as pd
import pytest

from credit_xai.data import CATEGORICAL
from credit_xai.drift import (
    PSI_DRIFT,
    PSI_STABLE,
    SHAP_MIN_WIDTH,
    drift_summary,
    noise_floor,
    psi_categorical,
    psi_numeric,
    psi_status,
    quantile_edges,
)
from credit_xai.explain import shap_values
from monitoring.common import IMPORTANT_FEATURE, SCENARIOS, make_batch, pick_unimportant


# --------------------------------------------------------------------------- PSI unitaires
def test_psi_identical_is_zero():
    x = np.random.default_rng(0).normal(size=1000)
    assert psi_numeric(x, x) == pytest.approx(0, abs=1e-9)
    assert psi_categorical(list("aabbc"), list("aabbc")) == pytest.approx(0, abs=1e-9)


def test_psi_same_distribution_is_small_and_shift_is_large():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=2000)
    assert psi_numeric(ref, rng.normal(size=2000)) < PSI_STABLE
    assert psi_numeric(ref, rng.normal(loc=1.0, size=2000)) > PSI_DRIFT


def test_psi_categorical_new_category_counts():
    assert psi_categorical(["a"] * 90 + ["b"] * 10, ["a"] * 50 + ["c"] * 50) > PSI_DRIFT


def test_min_width_merges_close_edges():
    ref = np.r_[np.linspace(0, 0.05, 500), np.linspace(1, 2, 500)]
    assert len(quantile_edges(ref)) == 9
    assert len(quantile_edges(ref, min_width=0.1)) < 9
    # une dérive minuscule à l'intérieur d'une zone < min_width n'est pas comptée
    cur = np.r_[np.full(500, 0.05), np.linspace(1, 2, 500)]
    assert psi_numeric(ref, cur) > PSI_DRIFT
    assert psi_numeric(ref, cur, min_width=SHAP_MIN_WIDTH) < PSI_STABLE


def test_psi_status_thresholds():
    assert [psi_status(v) for v in (0.05, 0.1, 0.25, 0.26)] == ["stable", "modéré", "modéré", "dérive"]
    # seuil d'alerte relevé par le plancher de bruit
    assert psi_status(0.26, drift_threshold=0.3) == "modéré"
    assert psi_status(0.31, drift_threshold=0.3) == "dérive"


# --------------------------------------------------------------------------- plancher de bruit (bootstrap)
@pytest.fixture(scope="module")
def toy_reference():
    rng = np.random.default_rng(3)
    inputs = pd.DataFrame({"x": rng.normal(size=1000), "c": rng.choice(list("abc"), 1000)})
    shap = pd.DataFrame({"x": rng.normal(scale=0.5, size=1000), "c": rng.normal(scale=0.2, size=1000)})
    return inputs, shap


def test_noise_floor_is_deterministic_and_follows_the_rule(toy_reference):
    inputs, shap = toy_reference
    f1 = noise_floor(inputs, shap, 200, ["c"], n_boot=500)
    f2 = noise_floor(inputs, shap, 200, ["c"], n_boot=500)
    assert f1 == f2
    assert f1["n_boot"] >= 500 and f1["n"] == 200
    assert 0 < f1["input_median"] <= f1["input_p95"] and 0 < f1["shap_median"] <= f1["shap_p95"]
    assert f1["input_threshold"] == max(PSI_DRIFT, f1["input_p95"])
    assert f1["shap_threshold"] == max(PSI_DRIFT, f1["shap_p95"])


def test_noise_floor_grows_for_small_batches(toy_reference):
    inputs, shap = toy_reference
    small, large = (noise_floor(inputs, shap, n, ["c"], n_boot=500) for n in (30, 500))
    assert small["input_p95"] > large["input_p95"]
    assert small["input_threshold"] > PSI_DRIFT  # petit lot : le bruit seul dépasse 0,25 → seuil relevé


def test_floor_raises_alert_threshold_in_summary(toy_reference):
    inputs, shap = toy_reference
    floor = noise_floor(inputs, shap, 30, ["c"], n_boot=500)
    r = drift_summary(inputs, inputs.iloc[:30], shap, shap.iloc[:30], ["c"], floor=floor)
    assert r["alert_threshold_input"] == floor["input_threshold"] > PSI_DRIFT
    assert r["noise_floor"] == floor


# --------------------------------------------------------------------------- scénarios (modèle entraîné)
@pytest.fixture(scope="module")
def scenario_results(trained):
    pipe, expl, s = trained["pipeline"], trained["explainer"], trained["split"]
    ref_shap, _ = shap_values(pipe, expl, s.X_train)
    floor = noise_floor(s.X_train, ref_shap, len(s.X_test), CATEGORICAL)
    unimportant, qualified = pick_unimportant(pipe, expl, s.X_test, s.X_train)
    out = {"_unimportant": unimportant, "_qualified": qualified}
    for name in SCENARIOS:
        batch = make_batch(name, s.X_test, unimportant=unimportant, reference=s.X_train)
        cur_shap, _ = shap_values(pipe, expl, batch)
        out[name] = drift_summary(s.X_train, batch, ref_shap, cur_shap, CATEGORICAL, floor=floor)
    return out


def test_noise_floor_for_scenario_batches(scenario_results):
    f = scenario_results["normal"]["noise_floor"]
    assert f["n"] == 200 and f["n_boot"] >= 500
    # lots de 200 : le bruit d'échantillonnage reste sous 0,25 → la règle conserve le seuil 0,25
    assert f["input_p95"] < PSI_DRIFT and f["shap_p95"] < PSI_DRIFT
    assert scenario_results["normal"]["alert_threshold_input"] == PSI_DRIFT


def test_normal_batch_has_no_alert(scenario_results):
    r = scenario_results["normal"]
    assert r["max_psi_input"] < PSI_STABLE
    assert r["max_psi_shap"] < PSI_STABLE
    assert r["spearman_importance"] > 0.95
    assert r["status"] == "stable"


def test_drift_on_important_feature_moves_inputs_and_explanations(scenario_results):
    t = scenario_results["drift_important"]["table"]
    assert t.loc[IMPORTANT_FEATURE, "psi_input"] > PSI_DRIFT
    assert t.loc[IMPORTANT_FEATURE, "psi_shap"] > PSI_DRIFT
    assert scenario_results["drift_important"]["status_shap"] == "dérive"


def test_drift_on_unimportant_feature_leaves_explanations_stable(scenario_results):
    r, f = scenario_results["drift_unimportant"], scenario_results["_unimportant"]
    t = r["table"]
    assert t.loc[f, "psi_input"] > PSI_DRIFT
    if not scenario_results["_qualified"]:
        # modèle (autre plateforme) où aucune variable ne dérive sans bouger les SHAP : effet nettement moindre
        assert r["status_input"] == "dérive"
        assert r["max_psi_shap"] < scenario_results["drift_important"]["max_psi_shap"] / 3
        warnings.warn(f"Aucune variable ne dérive sans déplacer les SHAP sur ce modèle ({f} retenue)", stacklevel=1)
        return
    assert t.loc[f, "psi_shap"] < PSI_STABLE
    assert r["max_psi_shap"] < PSI_STABLE
    assert r["status_input"] == "dérive" and r["status_shap"] == "stable"
    # le PSI SHAP brut (sans largeur minimale) est au moins aussi alarmiste
    assert t.loc[f, "psi_shap_raw"] >= t.loc[f, "psi_shap"]


def test_unimportant_feature_is_really_unimportant(trained, scenario_results):
    from monitoring.common import explanation_sensitivity

    imp, f, s = trained["importance"], scenario_results["_unimportant"], trained["split"]
    sens = explanation_sensitivity(trained["pipeline"], trained["explainer"], s.X_test, s.X_train)
    if os.getenv("GITHUB_ACTIONS"):  # visible sans connexion dans les annotations du run
        table = sens.round(3).to_string().replace("\n", "%0A")
        print(f"::notice title=Sensibilité des explications (drift_unimportant)::{table}")
    assert sens.loc[f, "psi_input"] > PSI_DRIFT
    if scenario_results["_qualified"]:
        assert sens.loc[f, "max_psi_shap"] < PSI_STABLE
    # la même perturbation sur la variable importante déplace, elle, les explications
    assert sens.loc[IMPORTANT_FEATURE, "max_psi_shap"] > PSI_DRIFT
    assert sens.loc[f, "importance"] < sens.loc[IMPORTANT_FEATURE, "importance"] / 3
    assert IMPORTANT_FEATURE in imp.index[:3]


def test_unimportant_batch_respects_schema(trained):
    from credit_xai.schema import CreditApplication
    from monitoring.simulate import to_payload

    s = trained["split"]
    for f in ("existing_credits", "residence_since", "other_parties"):
        batch = make_batch("drift_unimportant", s.X_test, unimportant=f, reference=s.X_train)
        assert (batch[f].astype(str) != s.X_test[f].astype(str)).mean() > 0.3
        for _, row in batch.head(50).iterrows():
            CreditApplication(**to_payload(row))


# --------------------------------------------------------------------------- chaîne complète via l'API
def test_simulate_report_and_mlflow_run(trained, tmp_path):
    from monitoring import psi_report
    from monitoring.simulate import simulate

    log_dir, out_dir = tmp_path / "logs", tmp_path / "reports"
    paths = simulate(n=20, tracking_uri=trained["tracking_uri"], log_dir=log_dir)
    assert set(paths) == set(SCENARIOS)
    for p in paths.values():
        lines = p.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 20 and "shap" in json.loads(lines[0])

    summary = psi_report.main(tracking_uri=trained["tracking_uri"], log_dir=log_dir, out_dir=out_dir)
    for f in ("summary.json", "psi_heatmap.png", "importance_shift.png", *(f"psi_{s}.csv" for s in SCENARIOS)):
        assert (out_dir / f).exists(), f
    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert set(saved["scenarios"]) == set(SCENARIOS)
    assert pd.read_csv(out_dir / "psi_normal.csv").shape[0] == len(trained["importance"])

    run = mlflow.MlflowClient(tracking_uri=trained["tracking_uri"]).get_run(summary["mlflow_run_id"])
    assert run.data.tags["run_type"] == "monitoring"
    assert run.data.tags["monitored_run_id"] == summary["model"]["run_id"]
    assert "drift_important_max_psi_shap" in run.data.metrics
    for key in ("noise_floor_input_p95", "noise_floor_shap_p95", "alert_threshold_input", "alert_threshold_shap"):
        assert f"normal_{key}" in run.data.metrics
    assert saved["scenarios"]["normal"]["noise_floor"]["n"] == 20


def test_evidently_report_inputs_and_shap(trained, tmp_path):
    from monitoring import evidently_report
    from monitoring.simulate import simulate

    log_dir = tmp_path / "logs"
    simulate(scenarios=["drift_important"], n=40, tracking_uri=trained["tracking_uri"], log_dir=log_dir)
    paths = evidently_report.main(tracking_uri=trained["tracking_uri"], log_dir=log_dir, out_dir=tmp_path,
                                  scenarios=["drift_important"])
    html = paths["drift_important"].read_text(encoding="utf-8")
    assert "shap_duration" in html and "duration" in html  # entrées et SHAP dans le même rapport
    assert "Drifted Columns" in html
