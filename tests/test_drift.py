"""Monitoring : PSI, statuts, scénarios de dérive et chaîne simulation → rapport → MLflow."""
from __future__ import annotations

import json

import mlflow
import numpy as np
import pandas as pd
import pytest

from credit_xai import config
from credit_xai.data import CATEGORICAL, FEATURES, load_credit, split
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
from monitoring.common import IMPORTANT_FEATURE, SCENARIOS, UNIMPORTANT_FEATURE, load_reference, make_batch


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


# --------------------------------------------------------------------------- scénarios (champion versionné)
# Le champion figé dans models/champion/ est identique sur toutes les plateformes : un modèle réentraîné ne l'est
# pas (XGBoost Windows ≠ Linux), donc les attentes de dérive se vérifient sur ce modèle-là.
@pytest.fixture(scope="module")
def champion():
    inner = mlflow.pyfunc.load_model(str(config.CHAMPION_DIR / "model")).unwrap_python_model()
    return inner, load_reference(champion_dir=config.CHAMPION_DIR)


@pytest.fixture(scope="module")
def scenario_results(champion):
    inner, ref = champion
    X, y = load_credit()
    X_test = split(X[FEATURES], y).X_test
    floor = noise_floor(ref.inputs, ref.shap, len(X_test), CATEGORICAL)
    out = {}
    for name in SCENARIOS:
        batch = make_batch(name, X_test)
        cur_shap, _ = shap_values(inner.pipeline, inner.explainer, batch)
        out[name] = drift_summary(ref.inputs, batch, ref.shap, cur_shap, CATEGORICAL, floor=floor)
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
    r = scenario_results["drift_unimportant"]
    t = r["table"]
    assert t.loc[UNIMPORTANT_FEATURE, "psi_input"] > PSI_DRIFT
    assert t.loc[UNIMPORTANT_FEATURE, "psi_shap"] < PSI_STABLE
    assert r["max_psi_shap"] < PSI_STABLE
    assert r["status_input"] == "dérive" and r["status_shap"] == "stable"
    # le PSI SHAP brut (sans largeur minimale) aurait signalé une fausse dérive d'explication
    assert t.loc[UNIMPORTANT_FEATURE, "psi_shap_raw"] > PSI_DRIFT > t.loc[UNIMPORTANT_FEATURE, "psi_shap"]


def test_unimportant_feature_is_really_unimportant(champion):
    imp = champion[1].shap.abs().mean().sort_values(ascending=False)
    assert imp.index[-1] == UNIMPORTANT_FEATURE
    assert IMPORTANT_FEATURE in imp.index[:3]


def test_versioned_champion_is_portable():
    """Aucun chemin absolu (Windows ou POSIX) dans MLmodel : le champion versionné se charge partout."""
    import ntpath
    import posixpath

    import yaml

    flavor = yaml.safe_load((config.CHAMPION_DIR / "model" / "MLmodel").read_text(encoding="utf-8"))
    code = flavor["flavors"]["python_function"]["model_code_path"]
    assert ntpath.basename(code) == posixpath.basename(code) == code
    assert (config.CHAMPION_DIR / "model" / code).exists()


def test_versioned_champion_matches_its_registry_info(champion):
    inner, ref = champion
    info = json.loads((config.CHAMPION_DIR / "registry_info.json").read_text(encoding="utf-8"))
    assert ref.model_version == info["version"] and ref.run_id == info["run_id"]
    assert abs(inner.threshold - float(info["tags"]["threshold"])) < 1e-6
    assert set(ref.shap.columns) == set(FEATURES) == set(ref.inputs.columns)


# --------------------------------------------------------------------------- chaîne complète via l'API
def test_simulate_report_and_mlflow_run(trained, tmp_path):
    from monitoring import psi_report
    from monitoring.simulate import simulate

    log_dir, out_dir = tmp_path / "logs", tmp_path / "reports"
    paths = simulate(n=20, tracking_uri=trained["tracking_uri"], log_dir=log_dir)  # champion versionné
    assert set(paths) == set(SCENARIOS)
    for p in paths.values():
        lines = p.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 20 and "shap" in json.loads(lines[0])

    # MLflow : suivi de test (le run de monitoring ne doit pas polluer mlflow.db du dépôt)
    summary = psi_report.main(tracking_uri=trained["tracking_uri"], log_dir=log_dir, out_dir=out_dir)
    for f in ("summary.json", "psi_heatmap.png", "importance_shift.png", *(f"psi_{s}.csv" for s in SCENARIOS)):
        assert (out_dir / f).exists(), f
    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert set(saved["scenarios"]) == set(SCENARIOS)
    assert pd.read_csv(out_dir / "psi_normal.csv").shape[0] == len(FEATURES)

    info = json.loads((config.CHAMPION_DIR / "registry_info.json").read_text(encoding="utf-8"))
    run = mlflow.MlflowClient(tracking_uri=trained["tracking_uri"]).get_run(summary["mlflow_run_id"])
    assert run.data.tags["run_type"] == "monitoring"
    assert run.data.tags["monitored_run_id"] == summary["model"]["run_id"] == info["run_id"]
    assert "drift_important_max_psi_shap" in run.data.metrics
    for key in ("noise_floor_input_p95", "noise_floor_shap_p95", "alert_threshold_input", "alert_threshold_shap"):
        assert f"normal_{key}" in run.data.metrics
    assert saved["scenarios"]["normal"]["noise_floor"]["n"] == 20


def test_evidently_report_inputs_and_shap(tmp_path):
    from monitoring import evidently_report
    from monitoring.simulate import simulate

    log_dir = tmp_path / "logs"
    simulate(scenarios=["drift_important"], n=40, log_dir=log_dir)
    paths = evidently_report.main(log_dir=log_dir, out_dir=tmp_path, scenarios=["drift_important"])
    html = paths["drift_important"].read_text(encoding="utf-8")
    assert "shap_duration" in html and "duration" in html  # entrées et SHAP dans le même rapport
    assert "Drifted Columns" in html
