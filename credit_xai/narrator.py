"""Bonus XAI + GenAI : reformulation du top-3 SHAP en français par un LLM local (Ollama), avec secours.

Le LLM ne reçoit que la décision, la probabilité et le top-3 SHAP : il reformule, il ne décide rien.
Si Ollama est désactivé, absent, lent (timeout court) ou renvoie une réponse inexploitable, on renvoie un texte
de secours déterministe construit à partir des mêmes éléments.
"""
from __future__ import annotations

import os
import time

import httpx

from credit_xai.schema import FEATURE_LABELS

DEFAULT_MODEL = "llama3.2"


def _pct(x: float, digits: int = 0) -> str:
    return f"{x * 100:.{digits}f} %".replace(".", ",")


def _value(v) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def fallback_text(pred: dict) -> str:
    """Texte déterministe : décision, probabilité vs seuil, top-3 avec sens de l'effet."""
    verdict = "refusée" if pred["decision"] == "refus" else "acceptée"
    factors = " ; ".join(
        f"{FEATURE_LABELS.get(f['feature'], f['feature'])} « {_value(f['value'])} » {f['effect']}"
        for f in pred["top3"]
    )
    return (
        f"Demande {verdict} : probabilité de défaut estimée à {_pct(pred['probability'])} "
        f"pour un seuil de {_pct(pred['threshold'], 1)}. Principaux facteurs : {factors}."
    )


def build_prompt(pred: dict) -> str:
    # pas de contributions chiffrées dans le prompt : le LLM les recopiait (log-odds incompréhensibles pour un client)
    factors = " ; ".join(
        f"{FEATURE_LABELS.get(f['feature'], f['feature'])} = {_value(f['value'])} ({f['effect']})"
        for f in pred["top3"]
    )
    verdict = "refusée" if pred["decision"] == "refus" else "acceptée"
    return (
        "Tu expliques une décision de crédit à un client, en français, de façon claire et neutre.\n"
        f"Décision : demande {verdict}, risque de défaut estimé à {_pct(pred['probability'])} "
        f"(seuil de refus : {_pct(pred['threshold'], 1)}).\n"
        f"Les trois facteurs qui ont le plus pesé : {factors}.\n"
        "Consignes : UN seul paragraphe de 2 phrases au maximum, sans liste ni puces ; cite la décision puis ces "
        "trois facteurs uniquement, avec leur sens ; n'invente aucun autre facteur ni chiffre ; pas de conseil.\n"
        "Exemple de style : « Votre demande est acceptée, avec un risque de défaut estimé à 8 %. Votre épargne "
        "importante et la courte durée du crédit réduisent le risque, tandis que le montant élevé l'augmente. »\n"
        "Texte :"
    )


class OllamaNarrator:
    def __init__(
        self,
        url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.url = (url or os.getenv("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.preferred = model or os.getenv("OLLAMA_MODEL")
        self.timeout = timeout if timeout is not None else float(os.getenv("OLLAMA_TIMEOUT", "8"))
        self.enabled = enabled if enabled is not None else os.getenv("LLM_ENABLED", "1") not in {"0", "false", "no"}
        self._cache: tuple[float, list[str] | None] | None = None

    # --- détection
    def available_models(self, ttl: float = 30.0) -> list[str] | None:
        """Modèles Ollama installés (None si Ollama injoignable). Mis en cache `ttl` secondes."""
        if not self.enabled:
            return None
        now = time.monotonic()
        if self._cache and now - self._cache[0] < ttl:
            return self._cache[1]
        try:
            r = httpx.get(f"{self.url}/api/tags", timeout=1.0)
            r.raise_for_status()
            models = [m["name"] for m in r.json().get("models", [])]
        except (httpx.HTTPError, ValueError, KeyError):
            models = None
        self._cache = (now, models)
        return models

    def choose_model(self, models: list[str] | None) -> str:
        """OLLAMA_MODEL s'il est installé, sinon un llama3.2 installé, sinon le premier installé, sinon llama3.2."""
        models = models or []
        if self.preferred and (self.preferred in models or not models):
            return self.preferred
        for m in models:
            if m.startswith(DEFAULT_MODEL):
                return m
        return models[0] if models else DEFAULT_MODEL

    def status(self) -> dict:
        models = self.available_models()
        return {
            "enabled": self.enabled,
            "available": models is not None,
            "url": self.url,
            "model": self.choose_model(models) if models is not None else None,
            "installed_models": models or [],
        }

    # --- génération
    def narrate(self, pred: dict) -> tuple[str, str, str | None]:
        """Renvoie (texte, source 'llm' | 'fallback', modèle utilisé)."""
        models = self.available_models()
        if models is None:
            return fallback_text(pred), "fallback", None
        model = self.choose_model(models)
        try:
            r = httpx.post(
                f"{self.url}/api/generate",
                json={
                    "model": model,
                    "prompt": build_prompt(pred),
                    "stream": False,
                    "options": {"temperature": 0.2, "num_predict": 120},
                },
                timeout=httpx.Timeout(self.timeout, connect=1.0),
            )
            r.raise_for_status()
            text = " ".join(r.json().get("response", "").split()).strip("«»\"' ")
        except (httpx.HTTPError, ValueError):
            return fallback_text(pred), "fallback", None
        if not 20 <= len(text) <= 1000:
            return fallback_text(pred), "fallback", None
        return text, "llm", model
