"""Règle de promotion « explainability-aware », validation croisée et exclusion des attributs sensibles."""
from __future__ import annotations

import mlflow
import pandas as pd
import pytest

from credit_xai import config
from credit_xai.data import FEATURES, SENSITIVE
from credit_xai.governance import Candidate, decide_promotion, importance_spearman, summarize_cv
from credit_xai.pyfunc_model import shap_columns

IMP = pd.Series({"a": 0.9, "b": 0.5, "c": 0.3, "d": 0.1})


def cand(auc: float = 0.75, additivity_ok: bool = True, importance: pd.Series = IMP) -> Candidate:
    return Candidate(metrics={"cv_auc_mean": auc, "test_auc": auc}, importance=importance, additivity_ok=additivity_ok)


# --------------------------------------------------------------------------- unitaires
def test_additivity_failure_blocks_promotion_even_with_better_auc():
    d = decide_promotion(cand(auc=0.99, additivity_ok=False), cand(auc=0.70))
    assert not d.promote
    assert "additivité" in d.reasons[0]


def test_additivity_failure_blocks_promotion_without_champion():
    assert not decide_promotion(cand(additivity_ok=False), None).promote


def test_no_champion_promotes():
    d = decide_promotion(cand(), None)
    assert d.promote and d.spearman is None


def test_auc_within_non_inferiority_margin_promotes():
    d = decide_promotion(cand(auc=0.75 - config.AUC_NON_INFERIORITY_MARGIN / 2), cand(auc=0.75))
    assert d.promote and d.auc_metric == "cv_auc_mean"


def test_auc_below_margin_is_refused():
    d = decide_promotion(cand(auc=0.70), cand(auc=0.75))
    assert not d.promote and d.reasons[0].startswith("refusée")


def test_falls_back_to_test_auc_when_champion_has_no_cv():
    champion = Candidate(metrics={"test_auc": 0.80}, importance=IMP)
    d = decide_promotion(cand(auc=0.75), champion)
    assert d.auc_metric == "test_auc" and not d.promote


def test_spearman_identical_and_reversed_rankings():
    assert importance_spearman(IMP, IMP) == pytest.approx(1.0)
    assert importance_spearman(IMP, IMP[::-1].set_axis(IMP.index)) == pytest.approx(-1.0)


def test_spearman_uses_common_features_only():
    champion = pd.concat([IMP, pd.Series({"personal_status": 2.0})])
    assert importance_spearman(IMP, champion) == pytest.approx(1.0)
    assert importance_spearman(IMP[["a", "b"]], IMP) is None


def test_low_spearman_alerts_but_does_not_block():
    reversed_imp = pd.Series(IMP.to_numpy()[::-1], index=IMP.index)
    d = decide_promotion(cand(importance=reversed_imp), cand())
    assert d.promote
    assert d.spearman == pytest.approx(-1.0)
    assert any("alerte" in r for r in d.reasons)


def test_summarize_cv_mean_and_std():
    cv = pd.DataFrame({"auc": [0.7, 0.8], "brier": [0.2, 0.1]})
    s = summarize_cv(cv, "_x")
    assert s["cv_auc_mean_x"] == pytest.approx(0.75)
    assert s["cv_auc_std_x"] == pytest.approx(0.0707107, rel=1e-5)
    assert set(s) == {"cv_auc_mean_x", "cv_auc_std_x", "cv_brier_mean_x", "cv_brier_std_x"}


# --------------------------------------------------------------------------- intégration (registre temporaire)
def test_cv_metrics_logged_with_sensitive_comparison(trained):
    m = trained["metrics"]
    assert len(trained["cv"]) == config.CV_FOLDS
    for key in ("cv_auc_mean", "cv_auc_std", "cv_brier_mean", "cv_brier_std",
                "cv_auc_mean_with_sensitive", "cv_auc_delta_without_sensitive"):
        assert key in m
    assert m["cv_auc_delta_without_sensitive"] == pytest.approx(m["cv_auc_mean"] - m["cv_auc_mean_with_sensitive"])
    assert m["shap_additivity_ok"] == 1.0


def test_model_never_uses_sensitive_features(trained):
    mlflow.set_tracking_uri(trained["tracking_uri"])
    model = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS}")
    X = trained["split"].X_test.head(5)
    assert not set(SENSITIVE) & set(X.columns)
    pred = model.predict(X)  # entrée sans attributs sensibles acceptée
    assert list(shap_columns(pred).columns) == FEATURES
    assert not set(SENSITIVE) & set(trained["importance"].index)


@pytest.fixture(scope="module")
def retrained(trained):
    """Second entraînement dans le même registre : compare au champion (chemin explainability-aware complet)."""
    import train

    return train.main(tracking_uri=trained["tracking_uri"], artifact_root=None)


def test_retraining_compares_shap_ranking_to_champion(trained, retrained):
    assert trained["promoted"]
    d = retrained["decision"]
    assert d.spearman == pytest.approx(1.0)  # entraînement déterministe → même classement SHAP
    assert d.promote and d.auc_metric == "cv_auc_mean"
    client = mlflow.MlflowClient(tracking_uri=trained["tracking_uri"])
    run = client.get_run(retrained["run_id"])
    assert run.data.metrics["shap_rank_spearman_vs_champion"] == pytest.approx(1.0)
    mv = client.get_model_version_by_alias(config.MODEL_NAME, config.CHAMPION_ALIAS)
    assert str(mv.version) == retrained["model_version"]
    assert "promotion" in mv.tags
