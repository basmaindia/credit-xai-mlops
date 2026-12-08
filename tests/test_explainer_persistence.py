"""Persistance de l'explainer : le pyfunc rechargé depuis le registre doit reproduire exactement les SHAP.

Test CI obligatoire (voir CLAUDE.md) + test xfail qui documente le bug de sérialisation SHAP 0.50/0.51.
"""
from __future__ import annotations

import io

import mlflow
import numpy as np
import pytest
import shap

from credit_xai import config
from credit_xai.explain import model_margin, shap_values
from credit_xai.pyfunc_model import logit, shap_columns


@pytest.fixture(scope="module")
def reloaded(trained):
    mlflow.set_tracking_uri(trained["tracking_uri"])
    return mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS}")


def test_champion_alias_points_to_trained_version(trained):
    client = mlflow.MlflowClient(tracking_uri=trained["tracking_uri"])
    mv = client.get_model_version_by_alias(config.MODEL_NAME, config.CHAMPION_ALIAS)
    assert str(mv.version) == trained["model_version"]  # MLflow 3.18 : version entière
    assert mv.run_id == trained["run_id"]
    assert mv.tags["model_version"] == str(mv.version)
    assert mv.tags["run_id"] == trained["run_id"]


def test_reloaded_pyfunc_reproduces_original_shap(trained, reloaded):
    X = trained["split"].X_test
    pred = reloaded.predict(X)
    original, base = shap_values(trained["pipeline"], trained["explainer"], X)
    np.testing.assert_allclose(shap_columns(pred).to_numpy(), original.to_numpy(), atol=1e-6)
    np.testing.assert_allclose(pred["base_value"].to_numpy(), base, atol=1e-6)
    np.testing.assert_allclose(pred["probability"].to_numpy(), trained["pipeline"].predict_proba(X)[:, 1], atol=1e-7)


def test_reloaded_pyfunc_additivity(trained, reloaded):
    """base + Σ SHAP = marge du modèle (log-odds) = logit(probabilité renvoyée)."""
    X = trained["split"].X_test
    pred = reloaded.predict(X)
    total = pred["base_value"].to_numpy() + shap_columns(pred).to_numpy().sum(axis=1)
    np.testing.assert_allclose(total, model_margin(trained["pipeline"], X), atol=config.ADDITIVITY_TOL)
    np.testing.assert_allclose(total, logit(pred["probability"].to_numpy()), atol=1e-3)


def test_reloaded_pyfunc_embeds_explainer_of_same_model(trained, reloaded):
    inner = reloaded.unwrap_python_model()
    assert isinstance(inner.explainer, shap.TreeExplainer)
    assert inner.threshold == pytest.approx(trained["threshold"]["threshold"])
    # l'explainer embarqué explique bien le classifieur embarqué (même booster) : additivité croisée
    X_enc = inner.pipeline.named_steps["prep"].transform(trained["split"].X_test)
    sv = inner.explainer(X_enc)
    margin = inner.pipeline.named_steps["clf"].predict(X_enc, output_margin=True)
    np.testing.assert_allclose(sv.base_values + sv.values.sum(axis=1), margin, atol=config.ADDITIVITY_TOL)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "Bug SHAP 0.50.0/0.51.0 : TreeExplainer.save() puis shap.Explainer.load() → "
        "ValueError('Unsupported encoder type found: None'), donc mlflow.shap.load_explainer est inutilisable "
        "(shap <= 0.49 incompatible avec XGBoost 3.x). strict=True : ce test échouera quand SHAP sera corrigé, "
        "signal pour revenir à mlflow.shap.load_explainer."
    ),
)
def test_shap_native_explainer_roundtrip_is_broken(trained):
    buf = io.BytesIO()
    trained["explainer"].save(buf)
    buf.seek(0)
    shap.Explainer.load(buf)
