"""Tests de l'API : schéma, 422, top-3, additivité sur la réponse, journalisation, /explain/text (secours), /health."""
from __future__ import annotations

import json
import typing

import numpy as np
import pytest
from fastapi.testclient import TestClient

from credit_xai import config
from credit_xai.data import FEATURES, SENSITIVE
from credit_xai.narrator import OllamaNarrator, fallback_text
from credit_xai.pyfunc_model import logit
from credit_xai.schema import EXAMPLE_APPLICATION, CreditApplication


@pytest.fixture(scope="module")
def log_path(tmp_path_factory):
    return tmp_path_factory.mktemp("logs") / "predictions.jsonl"


@pytest.fixture(scope="module")
def client(trained, log_path):
    from app import create_app

    app = create_app(
        model_uri=f"models:/{config.MODEL_NAME}@{config.CHAMPION_ALIAS}",
        tracking_uri=trained["tracking_uri"],
        log_path=str(log_path),
        llm_enabled=False,
    )
    with TestClient(app) as c:
        yield c


def real_applications(trained, n=5) -> list[dict]:
    X = trained["split"].X_test.head(n)
    return [{k: (v if isinstance(v, str) else (int(v) if k != "credit_amount" else float(v)))
             for k, v in row.items()} for _, row in X.iterrows()]


# --------------------------------------------------------------------------- schéma
def test_schema_has_exactly_the_18_model_features():
    assert list(CreditApplication.model_fields) == [
        f for f in EXAMPLE_APPLICATION
    ] and sorted(CreditApplication.model_fields) == sorted(FEATURES)


def test_schema_modalities_cover_encoder_categories(trained):
    """Toute modalité vue à l'entraînement est acceptée par l'API (pas de 422 sur un dossier réel)."""
    enc = trained["pipeline"].named_steps["prep"].named_transformers_["cat"]
    for col, cats in zip(enc.feature_names_in_, enc.categories_, strict=True):
        allowed = set(typing.get_args(CreditApplication.model_fields[col].annotation))
        assert set(cats) <= allowed, col


def test_response_schema(client):
    r = client.post("/predict", json=EXAMPLE_APPLICATION)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"prediction_id", "probability", "decision", "threshold", "base_value", "top3",
                         "shap_values", "model_version", "run_id"}
    assert 0 <= body["probability"] <= 1
    assert body["decision"] == ("refus" if body["probability"] >= body["threshold"] else "accord")
    assert list(body["shap_values"]) == FEATURES
    assert len(body["top3"]) == 3
    for f in body["top3"]:
        assert set(f) == {"feature", "label", "value", "contribution", "effect"}
        assert f["value"] == EXAMPLE_APPLICATION[f["feature"]]
        assert f["effect"] == ("augmente le risque" if f["contribution"] > 0 else "diminue le risque")
    assert "X-Process-Time-ms" in r.headers


# --------------------------------------------------------------------------- 422
@pytest.mark.parametrize(
    "patch",
    [
        {"checking_status": "beaucoup"},  # modalité inconnue
        {"purpose": "vacances"},
        {"duration": 0},  # hors bornes
        {"age": 12},
        {"credit_amount": -5},
        {"duration": "six"},  # mauvais type
        {"personal_status": "male single"},  # attribut sensible refusé (extra="forbid")
        {"foreign_worker": "yes"},
    ],
)
def test_invalid_input_returns_422(client, patch):
    assert client.post("/predict", json={**EXAMPLE_APPLICATION, **patch}).status_code == 422


def test_missing_field_returns_422(client):
    payload = {k: v for k, v in EXAMPLE_APPLICATION.items() if k != "checking_status"}
    assert client.post("/predict", json=payload).status_code == 422


# --------------------------------------------------------------------------- explications
def test_top3_sorted_by_abs_shap_and_matches_full_shap(client, trained):
    for app_ in real_applications(trained):
        body = client.post("/predict", json=app_).json()
        contribs = [abs(f["contribution"]) for f in body["top3"]]
        assert contribs == sorted(contribs, reverse=True)
        expected = sorted(body["shap_values"], key=lambda f: (-abs(body["shap_values"][f]), f))[:3]
        assert [f["feature"] for f in body["top3"]] == expected


def test_top3_is_stable_across_calls(client):
    a = client.post("/predict", json=EXAMPLE_APPLICATION).json()
    b = client.post("/predict", json=EXAMPLE_APPLICATION).json()
    assert a["top3"] == b["top3"] and a["probability"] == b["probability"]


def test_additivity_on_response(client, trained):
    for app_ in real_applications(trained):
        body = client.post("/predict", json=app_).json()
        total = body["base_value"] + sum(body["shap_values"].values())
        assert total == pytest.approx(float(logit(np.array(body["probability"]))), abs=1e-3)


def test_api_matches_offline_model(client, trained):
    apps = real_applications(trained)
    probas = [client.post("/predict", json=a).json()["probability"] for a in apps]
    expected = trained["pipeline"].predict_proba(trained["split"].X_test.head(len(apps)))[:, 1]
    np.testing.assert_allclose(probas, expected, atol=1e-6)


# --------------------------------------------------------------------------- journalisation
def test_predictions_are_logged(client, log_path):
    r = client.post("/predict", json=EXAMPLE_APPLICATION).json()
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    rec = next(x for x in records if x["prediction_id"] == r["prediction_id"])
    assert rec["endpoint"] == "predict"
    assert rec["inputs"] == EXAMPLE_APPLICATION
    assert rec["probability"] == r["probability"]
    assert rec["shap"] == r["shap_values"] and len(rec["shap"]) == len(FEATURES)
    assert rec["model_version"] == r["model_version"] and rec["run_id"] == r["run_id"]
    assert {"timestamp", "threshold", "base_value", "decision", "latency_ms"} <= set(rec)


# --------------------------------------------------------------------------- /explain/text (secours)
def test_explain_text_fallback(client):
    r = client.post("/explain/text", json=EXAMPLE_APPLICATION)
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "fallback" and body["llm_model"] is None
    assert body["text"] == fallback_text(body)
    assert ("refusée" if body["decision"] == "refus" else "acceptée") in body["text"]
    for f in body["top3"]:
        assert f["label"] in body["text"]


def test_explain_text_rejects_invalid_input(client):
    assert client.post("/explain/text", json={**EXAMPLE_APPLICATION, "housing": "castle"}).status_code == 422


def test_narrator_falls_back_when_ollama_unreachable():
    n = OllamaNarrator(url="http://127.0.0.1:9", enabled=True, timeout=0.5)
    pred = {"decision": "accord", "probability": 0.05, "threshold": 1 / 6,
            "top3": [{"feature": "duration", "value": 6.0, "contribution": -1.2, "effect": "diminue le risque"}]}
    text, source, model = n.narrate(pred)
    assert source == "fallback" and model is None and text == fallback_text(pred)
    assert n.status()["available"] is False


def test_narrator_model_choice():
    n = OllamaNarrator(enabled=True)
    n.preferred = None
    assert n.choose_model(["mistral:latest", "llama3.2:3b"]) == "llama3.2:3b"
    assert n.choose_model(["mistral:latest"]) == "mistral:latest"
    assert n.choose_model([]) == "llama3.2"
    n.preferred = "qwen2.5:7b"
    assert n.choose_model(["qwen2.5:7b", "llama3.2"]) == "qwen2.5:7b"


# --------------------------------------------------------------------------- /health
def test_health(client, trained):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_explainer_match"] is True and all(body["checks"].values())
    assert {"registry_run_id_match", "registry_version_tag_match", "warmup_additivity"} <= set(body["checks"])
    assert body["run_id"] == trained["run_id"]
    assert body["model_version"] == trained["model_version"]
    assert body["threshold"] == pytest.approx(trained["threshold"]["threshold"])
    assert body["ollama"]["enabled"] is False and body["ollama"]["available"] is False


def test_openapi_has_no_sensitive_fields(client):
    props = client.get("/openapi.json").json()["components"]["schemas"]["CreditApplication"]["properties"]
    assert not set(SENSITIVE) & set(props)
