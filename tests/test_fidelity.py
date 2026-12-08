"""Contrôle de fidélité des textes LLM et repli « fallback_fidelity » (LLM simulé, sans Ollama)."""
from __future__ import annotations

import json
from typing import get_args

import pytest

from credit_xai.fidelity import check_factor_sentence, check_fidelity
from credit_xai.narrator import (
    KEYS,
    RESPONSE_SCHEMA,
    OllamaNarrator,
    build_prompt,
    compose,
    decision_sentence,
    fallback_text,
)
from credit_xai.phrasing import describe
from credit_xai.schema import EXAMPLE_APPLICATION, CreditApplication

TOP3 = [
    {"feature": "checking_status", "value": "<0", "contribution": 0.98, "effect": "augmente le risque"},
    {"feature": "duration", "value": 24.0, "contribution": 0.62, "effect": "augmente le risque"},
    {"feature": "credit_amount", "value": 1024.0, "contribution": -0.26, "effect": "diminue le risque"},
]
PRED = {"decision": "refus", "probability": 0.668, "threshold": 1 / 6, "top3": TOP3}

FAITHFUL = ("Votre demande est refusée, avec un risque de défaut estimé à 67 %. Le solde négatif de votre compte "
            "courant et la durée de 24 mois augmentent le risque, tandis que le montant modéré le réduit.")
# sorties réelles de llama3.2 observées le 08/12/2026 (la première oublie le montant)
REAL_FORGETS_AMOUNT = (
    "Votre demande est refusée, car le risque de défaut estimé à 67 % dépasse le seuil de refus de 16,7 %. "
    "Les facteurs qui ont le plus pesé sur cette décision sont votre solde du compte courant négatif, qui augmente "
    "le risque, ainsi que la durée du crédit de 24 mois, également susceptible d'augmenter le risque."
)
WRONG_DIRECTION = ("Votre demande est refusée. Votre compte courant et la durée de 24 mois réduisent le risque, "
                   "mais le montant l'augmente.")


# --------------------------------------------------------------------------- règles
def test_faithful_text_passes():
    r = check_fidelity(FAITHFUL, TOP3)
    assert r.ok and not r.missing and not r.wrong_direction


def test_forgotten_factor_detected():
    r = check_fidelity(REAL_FORGETS_AMOUNT, TOP3)
    assert not r.ok and r.missing == ["credit_amount"] and not r.wrong_direction


def test_wrong_direction_detected():
    r = check_fidelity(WRONG_DIRECTION, TOP3)
    assert not r.ok and set(r.wrong_direction) == {"checking_status", "duration", "credit_amount"}


def test_direction_before_mention_and_accents():
    top = [{"feature": "savings_status", "value": ">=1000", "effect": "diminue le risque"}]
    assert check_fidelity("Ce qui diminue le risque : votre EPARGNE importante.", top).ok
    assert check_fidelity("L’épargne réduit le risque.", top).ok


def test_defavorable_is_an_increase():
    top = [{"feature": "duration", "value": 48.0, "effect": "augmente le risque"}]
    assert check_fidelity("La durée de 48 mois est défavorable.", top).ok
    assert not check_fidelity("La durée de 48 mois est favorable.", top).ok


def test_categorical_value_counts_as_mention():
    top = [{"feature": "purpose", "value": "used car", "effect": "diminue le risque"}]
    assert check_fidelity("Financer une used car diminue le risque.", top).ok


def test_fallback_text_is_itself_faithful():
    assert check_fidelity(fallback_text(PRED), TOP3).ok


# --------------------------------------------------------------------------- libellés métier et contradictions
def _categories() -> dict[str, tuple]:
    return {name: get_args(f.annotation) for name, f in CreditApplication.model_fields.items()
            if get_args(f.annotation)}


def test_every_category_has_a_business_phrase():
    for feature, values in _categories().items():
        for v in values:
            phrase = describe(feature, v)
            assert "=" not in phrase and phrase != v, (feature, v)
    assert describe("checking_status", "no checking") == "pas de compte courant"
    assert describe("checking_status", "<0") == "compte courant débiteur"
    assert describe("duration", 24.0) == "durée du crédit de 24 mois"


@pytest.mark.parametrize("effect", ["augmente le risque", "diminue le risque"])
def test_fallback_is_faithful_for_every_value(effect):
    """Texte de secours = référence : il doit passer le contrôle strict pour toutes les modalités."""
    for feature, values in _categories().items():
        for v in values:
            top = [{"feature": feature, "value": v, "effect": effect}]
            pred = {"decision": "refus", "probability": 0.5, "threshold": 1 / 6, "top3": top}
            r = check_fidelity(fallback_text(pred), top)
            assert r.ok, (feature, v, r)


TOP3_22 = [
    {"feature": "checking_status", "value": "no checking", "effect": "diminue le risque"},
    {"feature": "credit_history", "value": "critical/other existing credit", "effect": "diminue le risque"},
    {"feature": "duration", "value": 12.0, "effect": "diminue le risque"},
]


def test_no_checking_account_cannot_be_described_as_a_balance():
    # sortie réelle de llama3.2 (capture du 08/12/2026), acceptée par le contrôle d'origine
    real = ("Votre demande est acceptée, avec un risque de défaut estimé à 4 %. Les facteurs qui ont le plus pesé sur "
            "cette décision sont votre solde du compte courant, votre historique de crédit et la durée du crédit, qui "
            "ont tous contribué à réduire le risque de défaut.")
    assert check_fidelity(real, TOP3_22, check_values=False).ok
    r = check_fidelity(real, TOP3_22)
    assert not r.ok and r.contradictions == ["checking_status"]
    # la négation est exigée : « avoir un compte courant » est rejeté, « la non-existence d'un compte » accepté
    assert not check_fidelity("Le fait d'avoir un compte courant, l'historique critique et la durée de 12 mois "
                              "diminuent le risque.", TOP3_22).ok
    assert check_fidelity("La non-existence d'un compte courant diminue le risque, l'historique de crédit signalé "
                          "critique diminue aussi le risque et la durée du crédit de 12 mois diminue le risque.",
                          TOP3_22).ok


def test_savings_contradiction():
    top = [{"feature": "savings_status", "value": ">=1000", "effect": "diminue le risque"}]
    assert not check_fidelity("Votre faible épargne diminue le risque.", top).ok
    top = [{"feature": "savings_status", "value": "no known savings", "effect": "augmente le risque"}]
    assert not check_fidelity("Votre épargne importante augmente le risque.", top).ok
    assert check_fidelity("L'absence d'épargne connue augmente le risque.", top).ok


def test_misspelled_direction_still_read():
    top = [{"feature": "credit_history", "value": "critical/other existing credit", "effect": "diminue le risque"}]
    assert check_fidelity("L'historique de crédit signalé critique diminent le risque.", top).ok


def test_prompt_gives_written_factors_in_order_with_direction():
    prompt = build_prompt(PRED)
    case = prompt.split("À toi")[1]
    lines = [ln for ln in case.splitlines() if ln[:3] in ("1. ", "2. ", "3. ")]
    assert lines == ["1. compte courant débiteur : AUGMENTE le risque",
                     "2. durée du crédit de 24 mois : AUGMENTE le risque",
                     "3. montant du crédit de 1 024 DM : DIMINUE le risque"]
    assert "<0" not in case and "Exemple" in prompt and "DIMINUE le risque" in prompt.split("À toi")[0]
    assert "même si ce sens va à l'encontre de la décision" in prompt
    assert decision_sentence(PRED) in prompt and "JSON" in prompt


def test_generation_is_deterministic_and_structured(monkeypatch):
    sent = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": ' {"facteur_1": "a"} '}

    def fake_post(url, json, timeout):
        sent.update(json)
        return Resp()

    monkeypatch.setattr("credit_xai.narrator.httpx.post", fake_post)
    text = OllamaNarrator(enabled=True)._generate("prompt", "llama3.2", fmt=RESPONSE_SCHEMA)
    assert text == '{"facteur_1": "a"}'
    assert sent["options"]["temperature"] == 0.0 and sent["options"]["seed"] == 42
    assert sent["format"] == RESPONSE_SCHEMA and "stop" not in sent["options"]
    assert RESPONSE_SCHEMA["required"] == list(KEYS) and RESPONSE_SCHEMA["additionalProperties"] is False


# --------------------------------------------------------------------------- génération structurée (v3)
def test_decision_sentence_is_written_by_code():
    assert decision_sentence(PRED) == ("Votre demande est refusée : le risque de défaut est estimé à 67 %, "
                                       "au-dessus du seuil de 16,7 %.")
    # l'arrondi ne doit jamais contredire la comparaison au seuil : 16,65 % et non « 16,7 % … en dessous de 16,7 % »
    low = {**PRED, "decision": "accord", "probability": 0.1665}
    assert decision_sentence(low).endswith("16,65 %, en dessous du seuil de 16,7 %.")
    high = {**PRED, "probability": 0.1669}
    assert "17 %, au-dessus du seuil de 16,7 %" in decision_sentence(high)  # ordre respecté, pas de décimale


GOOD = {"facteur_1": "Votre compte courant débiteur augmente le risque.",
        "facteur_2": "La durée du crédit de 24 mois augmente le risque.",
        "facteur_3": "le montant du crédit de 1 024 DM diminue le risque"}


def test_compose_accepts_one_sentence_per_factor():
    text, r = compose(PRED, json.dumps(GOOD, ensure_ascii=False))
    assert r.ok, r
    assert text == (decision_sentence(PRED) + " Votre compte courant débiteur augmente le risque. La durée du crédit "
                    "de 24 mois augmente le risque. Le montant du crédit de 1 024 DM diminue le risque.")


@pytest.mark.parametrize("change, issue", [
    # ajout non fondé après le sens (cas réel du #2 avec le narrateur v2)
    ({"facteur_3": "Le montant du crédit de 1 024 DM diminue le risque, tandis que votre situation financière "
                   "générale n'a pas été évaluée en détail."}, "facteur_3:ajout_apres_le_sens"),
    ({"facteur_1": "Votre compte courant débiteur augmente le risque. Pensez à le renflouer."},
     "facteur_1:plusieurs_phrases"),
    ({"facteur_2": "La durée de 24 mois augmente le risque et le montant diminue le risque."},
     "facteur_2:plusieurs_sens"),
    ({"commentaire": "Nous restons à votre disposition."}, "cles:commentaire,facteur_1,facteur_2,facteur_3"),
])
def test_compose_rejects_any_extra_content(change, issue):
    _, r = compose(PRED, json.dumps({**GOOD, **change}, ensure_ascii=False))
    assert not r.ok and issue in r.structure


def test_compose_rejects_invalid_or_incomplete_json():
    _, r = compose(PRED, "Votre demande est refusée.")
    assert not r.ok and "json_invalide" in r.structure and len(r.missing) == 3
    _, r = compose(PRED, json.dumps({"facteur_1": GOOD["facteur_1"]}))
    assert not r.ok and r.missing == ["duration", "credit_amount"]


def test_factor_sentence_checks_direction_and_value():
    f = TOP3_22[0]  # pas de compte courant, diminue le risque
    assert check_factor_sentence("L'absence de compte courant diminue le risque.", f).ok
    assert check_factor_sentence("L'absence de compte courant diminue le risque de défaut.", f).ok
    assert check_factor_sentence("L'absence de compte courant augmente le risque.", f).wrong_direction
    assert check_factor_sentence("Le solde de votre compte courant diminue le risque.", f).contradictions
    long = "L'absence de compte courant " + "très " * 30 + "diminue le risque."
    assert "trop_longue" in check_factor_sentence(long, f).structure


# --------------------------------------------------------------------------- narrateur avec LLM simulé
def fake_narrator(monkeypatch, raw: str) -> OllamaNarrator:
    n = OllamaNarrator(enabled=True, timeout=1)
    monkeypatch.setattr(n, "available_models", lambda ttl=30.0: ["llama3.2:latest"])
    monkeypatch.setattr(n, "_generate", lambda prompt, model, **kw: raw)
    return n


FAITHFUL_JSON = json.dumps(GOOD, ensure_ascii=False)
FORGETS_AMOUNT_JSON = json.dumps({**GOOD, "facteur_3": "Votre profil a été étudié avec attention."},
                                 ensure_ascii=False)


def test_llm_faithful_text_is_returned(monkeypatch):
    n = fake_narrator(monkeypatch, FAITHFUL_JSON)
    nar = n.narrate(PRED)
    assert nar.source == "llm" and nar.text == compose(PRED, FAITHFUL_JSON)[0]
    assert nar.text.startswith(decision_sentence(PRED)) and nar.llm_model == "llama3.2:latest"
    assert nar.fidelity["ok"] is True


def test_llm_forgetting_a_factor_falls_back(monkeypatch):
    n = fake_narrator(monkeypatch, FORGETS_AMOUNT_JSON)
    nar = n.narrate(PRED)
    assert nar.source == "fallback_fidelity"
    assert nar.text == fallback_text(PRED)
    assert nar.fidelity == {"ok": False, "missing": ["credit_amount"], "wrong_direction": [], "contradictions": [],
                            "structure": ["facteur_3:ajout_apres_le_sens"]}


def test_fidelity_rate(monkeypatch):
    n = fake_narrator(monkeypatch, FAITHFUL_JSON)
    assert n.fidelity_rate() is None
    n.narrate(PRED)
    monkeypatch.setattr(n, "_generate", lambda prompt, model, **kw: FORGETS_AMOUNT_JSON)
    n.narrate(PRED)
    n.narrate(PRED)
    assert n.fidelity_rate() == pytest.approx(1 / 3)
    assert n.status()["stats"]["fidelity_failed"] == 2


def test_timeout_from_env(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_S", "60")
    assert OllamaNarrator().timeout == 60.0
    monkeypatch.delenv("LLM_TIMEOUT_S")
    assert OllamaNarrator().timeout == 8.0


# --------------------------------------------------------------------------- bout en bout (API)
def test_api_explain_text_fallback_fidelity(client, log_path, monkeypatch):
    original = client.app.state.narrator
    n = fake_narrator(monkeypatch, "Votre demande est examinée ; plusieurs éléments ont pesé.")  # pas du JSON
    client.app.state.narrator = n
    try:
        body = client.post("/explain/text", json=EXAMPLE_APPLICATION).json()
        assert body["source"] == "fallback_fidelity"
        assert body["text"] == fallback_text(body)
        assert body["fidelity"]["ok"] is False and len(body["fidelity"]["missing"]) == 3
        assert "json_invalide" in body["fidelity"]["structure"]
        rec = next(json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
                   if json.loads(line)["prediction_id"] == body["prediction_id"])
        assert rec["narration"]["source"] == "fallback_fidelity" and rec["narration"]["fidelity"]["ok"] is False
        health = client.get("/health").json()
        assert health["ollama"]["fidelity_rate"] == 0.0
    finally:
        client.app.state.narrator = original
