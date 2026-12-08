"""Contrôle de fidélité des textes LLM et repli « fallback_fidelity » (LLM simulé, sans Ollama)."""
from __future__ import annotations

import json
from typing import get_args

import pytest

from credit_xai.fidelity import check_fidelity
from credit_xai.narrator import OllamaNarrator, build_prompt, fallback_text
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
    lines = [ln for ln in case.splitlines() if ln.startswith("- ")]
    assert lines == ["- compte courant débiteur : AUGMENTE le risque",
                     "- durée du crédit de 24 mois : AUGMENTE le risque",
                     "- montant du crédit de 1 024 DM : DIMINUE le risque"]
    assert "<0" not in case and "Exemple" in prompt and "DIMINUE le risque" in prompt.split("À toi")[0]
    assert "même si la demande est refusée" in prompt


def test_generation_is_deterministic_and_cut_to_one_paragraph(monkeypatch):
    sent = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": " Votre demande est refusée. "}

    def fake_post(url, json, timeout):
        sent.update(json)
        return Resp()

    monkeypatch.setattr("credit_xai.narrator.httpx.post", fake_post)
    text = OllamaNarrator(enabled=True)._generate("prompt", "llama3.2")
    assert text == "Votre demande est refusée."
    assert sent["options"]["temperature"] == 0.0 and "\n\n" in sent["options"]["stop"]


# --------------------------------------------------------------------------- narrateur avec LLM simulé
def fake_narrator(monkeypatch, text: str) -> OllamaNarrator:
    n = OllamaNarrator(enabled=True, timeout=1)
    monkeypatch.setattr(n, "available_models", lambda ttl=30.0: ["llama3.2:latest"])
    monkeypatch.setattr(n, "_generate", lambda prompt, model: text)
    return n


def test_llm_faithful_text_is_returned(monkeypatch):
    n = fake_narrator(monkeypatch, FAITHFUL)
    nar = n.narrate(PRED)
    assert nar.source == "llm" and nar.text == FAITHFUL and nar.llm_model == "llama3.2:latest"
    assert nar.fidelity["ok"] is True


def test_llm_forgetting_a_factor_falls_back(monkeypatch):
    n = fake_narrator(monkeypatch, REAL_FORGETS_AMOUNT)
    nar = n.narrate(PRED)
    assert nar.source == "fallback_fidelity"
    assert nar.text == fallback_text(PRED)
    assert nar.fidelity == {"ok": False, "missing": ["credit_amount"], "wrong_direction": [], "contradictions": []}


def test_fidelity_rate(monkeypatch):
    n = fake_narrator(monkeypatch, FAITHFUL)
    assert n.fidelity_rate() is None
    n.narrate(PRED)
    monkeypatch.setattr(n, "_generate", lambda prompt, model: REAL_FORGETS_AMOUNT)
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
    n = fake_narrator(monkeypatch, "Votre demande est examinée ; plusieurs éléments ont pesé.")
    client.app.state.narrator = n
    try:
        body = client.post("/explain/text", json=EXAMPLE_APPLICATION).json()
        assert body["source"] == "fallback_fidelity"
        assert body["text"] == fallback_text(body)
        assert body["fidelity"]["ok"] is False and len(body["fidelity"]["missing"]) == 3
        rec = next(json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()
                   if json.loads(line)["prediction_id"] == body["prediction_id"])
        assert rec["narration"]["source"] == "fallback_fidelity" and rec["narration"]["fidelity"]["ok"] is False
        health = client.get("/health").json()
        assert health["ollama"]["fidelity_rate"] == 0.0
    finally:
        client.app.state.narrator = original
