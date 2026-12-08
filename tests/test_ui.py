"""Interface de démo Streamlit : formulaire issu du schéma de l'API, exemples, parcours complet sur une API réelle."""
from __future__ import annotations

import socket
import threading
import time
import typing

import pytest

from credit_xai.data import FEATURES, load_credit, split
from credit_xai.schema import CreditApplication
from ui.client import (
    RISK_DOWN_COLOR,
    RISK_UP_COLOR,
    ApiClient,
    factor_rows,
    fields_from_openapi,
    load_examples,
    outcome,
    same_application,
)


@pytest.fixture(scope="module")
def openapi():
    from app import create_app

    return create_app().openapi()  # schéma seul : pas de chargement du modèle


def test_form_fields_come_from_the_api_schema(openapi):
    fields = fields_from_openapi(openapi)
    assert [f.name for f in fields] == list(CreditApplication.model_fields)
    assert set(FEATURES) == {f.name for f in fields}
    by_name = {f.name: f for f in fields}
    for name, info in CreditApplication.model_fields.items():
        if typing.get_origin(info.annotation) is typing.Literal:  # catégorielle → liste déroulante des modalités
            assert by_name[name].kind == "category"
            assert by_name[name].options == typing.get_args(info.annotation)
    assert (by_name["duration"].kind, by_name["duration"].minimum, by_name["duration"].maximum) == ("int", 1, 120)
    assert by_name["credit_amount"].kind == "float"
    assert by_name["checking_status"].title == "Solde du compte courant"  # titres français du schéma


def test_examples_are_valid_test_set_dossiers():
    examples = load_examples()
    assert {0, 2} <= {e["id"] for e in examples}
    X, y = load_credit()
    X_test = split(X[FEATURES], y).X_test
    for e in examples:
        CreditApplication(**e["application"])  # accepté par l'API
        row = X_test.iloc[e["id"]]
        for k, v in row.items():
            assert e["application"][k] == (v if isinstance(v, str) else pytest.approx(float(v))), k
        y_test = split(X[FEATURES], y).y_test
        assert e["actual_default"] == bool(y_test.iloc[e["id"]] == 1), e["id"]  # issue réelle
        assert e["label"].endswith("défaut réel" if e["actual_default"] else "bon payeur réel")


@pytest.mark.parametrize("decision, actual_default, code, label, correct", [
    ("refus", True, "VP", "vrai positif", True),
    ("refus", False, "FP", "faux positif", False),
    ("accord", False, "VN", "vrai négatif", True),
    ("accord", True, "FN", "faux négatif", False),
])
def test_outcome_confusion_cell(decision, actual_default, code, label, correct):
    o = outcome(decision, actual_default)
    assert (o.code, o.label, o.correct) == (code, label, correct)
    assert o.actual == ("défaut réel" if actual_default else "bon payeur réel")
    with pytest.raises(ValueError):
        outcome("peut-être", True)


def test_same_application_tolerates_widget_types_only():
    app = load_examples()[0]["application"]
    widget_values = {k: (float(v) if not isinstance(v, str) else v) for k, v in app.items()}  # number_input
    assert same_application(widget_values, app)
    assert not same_application({**widget_values, "duration": app["duration"] + 1}, app)
    assert not same_application({**widget_values, "housing": "rent" if app["housing"] != "rent" else "own"}, app)


def test_factor_rows_colour_by_effect():
    rows = factor_rows([
        {"feature": "duration", "label": "durée du crédit (mois)", "value": 48.0, "contribution": 0.61,
         "effect": "augmente le risque"},
        {"feature": "savings_status", "label": "épargne", "value": ">=1000", "contribution": -0.4,
         "effect": "diminue le risque"},
    ])
    assert [r["couleur"] for r in rows] == [RISK_UP_COLOR, RISK_DOWN_COLOR]
    assert rows[0]["facteur"] == "durée du crédit (mois) = 48" and rows[1]["texte"] == "-0.40"


# --------------------------------------------------------------------------- parcours complet
@pytest.fixture(scope="module")
def live_api(tmp_path_factory):
    """API réelle (champion versionné, LLM désactivé) sur un port libre, dans un thread."""
    import uvicorn

    from app import create_app
    from monitoring.common import champion_model_args

    app = create_app(**champion_model_args(), log_path=str(tmp_path_factory.mktemp("ui") / "pred.jsonl"),
                     llm_enabled=False)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 90
    while not server.started:
        assert thread.is_alive() and time.time() < deadline, "l'API de test n'a pas démarré"
        time.sleep(0.2)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


def test_streamlit_app_end_to_end(live_api, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("CREDIT_API_URL", live_api)
    at = AppTest.from_file("../ui/streamlit_app.py", default_timeout=120).run()
    assert not at.exception
    assert len(at.selectbox) + len(at.number_input) >= 18  # 18 variables (+ choix de l'exemple)

    example = next(e for e in load_examples() if e["id"] == 2)
    at.sidebar.selectbox[0].set_value(load_examples().index(example)).run()
    at.button[0].click().run()  # « Évaluer le dossier »
    assert not at.exception

    expected = ApiClient(live_api).predict(example["application"], with_text=True)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Probabilité de défaut"] == f"{expected['probability']:.1%}"
    assert metrics["Seuil de décision"] == "0.167"
    assert metrics["Décision"] == ("Refusé" if expected["decision"] == "refus" else "Accordé")
    assert any(expected["text"] == i.value for i in at.info)  # texte du narrateur
    assert any("fallback" in c.value for c in at.caption)  # source affichée (LLM désactivé → secours)

    # issue réelle + badge de la matrice de confusion (#2 : défaut réel, refusé → vrai positif)
    expected_outcome = outcome(expected["decision"], example["actual_default"])
    assert "Issue réelle" not in metrics  # affichée à côté de la décision, pas en métrique
    line = next(m.value for m in at.markdown if "Issue réelle" in m.value)
    assert "-badge[" in line and expected_outcome.label.capitalize() in line and "**défaut réel**" in line

    # dossier modifié → ce n'est plus le dossier #2 : issue réelle inconnue, pas de badge
    duration = next(n for n in at.number_input if n.label == "Durée du crédit (mois)")
    duration.set_value(duration.value + 6)
    at.button[0].click().run()
    assert not at.exception
    line = next(m.value for m in at.markdown if "Issue réelle" in m.value)
    assert "inconnue" in line and not any("-badge[" in m.value for m in at.markdown)


def test_examples_cover_the_four_confusion_cells(live_api):
    """Les exemples montrent les 4 cas (VP, FP, VN, FN) avec le champion versionné servi par l'API."""
    client = ApiClient(live_api)
    codes = {outcome(client.predict(e["application"], with_text=False)["decision"], e["actual_default"]).code
             for e in load_examples()}
    assert codes == {"VP", "FP", "VN", "FN"}
