"""Bonus XAI + GenAI : explication en français du top-3 SHAP par un LLM local (Ollama), avec secours.

Génération structurée (v3) : la phrase de décision (décision, probabilité, seuil) est écrite par le code ; le LLM
ne rédige qu'UNE phrase par facteur, renvoyée en JSON ({"facteur_1": …, "facteur_2": …, "facteur_3": …}, schéma
imposé à Ollama, température 0). Chaque phrase est contrôlée isolément (`fidelity.check_factor_sentence`) : son
facteur cité avec le bon sens, sans contradiction avec la valeur, une seule phrase, un seul verbe de sens et rien
après « … le risque » ; toute clé ou phrase supplémentaire est rejetée. Le LLM ne peut donc plus ajouter de
commentaire non fondé : il reformule trois facteurs, il ne décide rien.
Si Ollama est désactivé, absent, lent ou renvoie une réponse inexploitable, ou si un contrôle échoue, on renvoie un
texte de secours déterministe (sources « fallback » / « fallback_fidelity »).
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass

import httpx

from credit_xai.fidelity import FidelityResult, check_factor_sentence, check_fidelity
from credit_xai.phrasing import describe

DEFAULT_MODEL = "llama3.2"
TEMPERATURE = 0.0  # déterministe : un même dossier reçoit toujours le même texte
NUM_PREDICT = 250
KEYS = ("facteur_1", "facteur_2", "facteur_3")
RESPONSE_SCHEMA = {  # sortie structurée imposée par Ollama : exactement trois phrases, aucune autre clé
    "type": "object",
    "properties": {k: {"type": "string"} for k in KEYS},
    "required": list(KEYS),
    "additionalProperties": False,
}


def _pct(x: float, digits: int = 0) -> str:
    return f"{x * 100:.{digits}f} %".replace(".", ",")


def factor_phrase(f: dict) -> str:
    """Libellé métier de la valeur (« pas de compte courant »), cf. credit_xai.phrasing."""
    return describe(f["feature"], f["value"])


def decision_sentence(pred: dict) -> str:
    """Phrase de décision écrite par le code (jamais par le LLM)."""
    p, t = pred["probability"], pred["threshold"]
    refused = pred["decision"] == "refus"
    shown_t = round(t * 100, 1)
    digits = 0  # assez de décimales pour que l'arrondi respecte l'ordre : jamais « 17 %, en dessous de 16,7 % »
    while digits < 3 and not (round(p * 100, digits) > shown_t if refused else round(p * 100, digits) < shown_t):
        digits += 1
    if refused:
        return (f"Votre demande est refusée : le risque de défaut est estimé à {_pct(p, digits)}, au-dessus du seuil "
                f"de {_pct(t, 1)}.")
    return (f"Votre demande est acceptée : le risque de défaut est estimé à {_pct(p, digits)}, en dessous du seuil "
            f"de {_pct(t, 1)}.")


def fallback_text(pred: dict) -> str:
    """Texte déterministe : décision, probabilité vs seuil, top-3 en libellés métier avec sens de l'effet."""
    verdict = "refusée" if pred["decision"] == "refus" else "acceptée"
    factors = " ; ".join(f"{factor_phrase(f)}, qui {f['effect']}" for f in pred["top3"])
    return (
        f"Demande {verdict} : probabilité de défaut estimée à {_pct(pred['probability'])} "
        f"pour un seuil de {_pct(pred['threshold'], 1)}. Principaux facteurs : {factors}."
    )


def _factor_lines(factors: list[tuple[str, str]]) -> str:
    return "\n".join(f"{i}. {phrase} : {effect.upper().replace(' LE RISQUE', '')} le risque"
                     for i, (phrase, effect) in enumerate(factors, 1))


# Exemple (few-shot) : le 3e facteur DIMINUE le risque d'une demande refusée, le cas que llama3.2 ratait.
FEW_SHOT = (
    "Facteurs :\n"
    + _factor_lines([("durée du crédit de 36 mois", "augmente le risque"),
                     ("pas d'épargne connue", "augmente le risque"),
                     ("propriétaire de son logement", "diminue le risque")])
    + '\nRéponse : {"facteur_1": "La durée du crédit de 36 mois augmente le risque.", '
    '"facteur_2": "L\'absence d\'épargne connue augmente le risque.", '
    '"facteur_3": "Le fait d\'être propriétaire de votre logement diminue le risque."}\n'
)


def build_prompt(pred: dict) -> str:
    # pas de contributions chiffrées (le LLM recopiait les log-odds) ; libellés métier (les codes bruts
    # « no checking » étaient mal interprétés) ; la phrase de décision est fournie, pas à réécrire
    factors = _factor_lines([(factor_phrase(f), f["effect"]) for f in pred["top3"]])
    return (
        "Tu rédiges, en français, l'explication d'une décision de crédit pour un client.\n"
        f"La phrase sur la décision est déjà écrite : « {decision_sentence(pred)} »\n"
        "Ta tâche : écrire UNE phrase courte par facteur ci-dessous, dans l'ordre, et rien d'autre.\n"
        "Règles pour chaque phrase :\n"
        "- elle ne parle que de son facteur, décrit avec ses propres mots, négations comprises (« pas de compte "
        "courant » signifie que le client n'a pas de compte : ne parle ni de son compte ni de son solde) ;\n"
        "- elle se termine par « augmente le risque. » ou « diminue le risque. », exactement selon le sens "
        "indiqué, même si ce sens va à l'encontre de la décision ;\n"
        "- aucun autre facteur, aucun commentaire, aucun conseil, aucun chiffre absent du facteur.\n"
        "Réponds uniquement en JSON, avec les clés facteur_1, facteur_2 et facteur_3.\n\n"
        f"Exemple\n{FEW_SHOT}\n"
        f"À toi\nFacteurs :\n{factors}\nRéponse :"
    )


def compose(pred: dict, raw: str) -> tuple[str, FidelityResult]:
    """Réponse JSON du LLM → texte final (phrase de décision du code + 3 phrases) et résultat des contrôles."""
    result = FidelityResult(ok=True)
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        result.structure.append("json_invalide")
        data = {}
    elif set(data) != set(KEYS):
        result.structure.append("cles:" + ",".join(sorted(map(str, data))))
    sentences = []
    for key, factor in zip(KEYS, pred["top3"], strict=True):
        sentence = " ".join(str(data.get(key, "")).split())
        sentence = sentence[:1].upper() + sentence[1:]
        if sentence and sentence[-1] not in ".!?":
            sentence += "."
        sentences.append(sentence)
        check = check_factor_sentence(sentence, factor)
        result.missing += check.missing
        result.wrong_direction += check.wrong_direction
        result.contradictions += check.contradictions
        result.structure += [f"{key}:{issue}" for issue in check.structure]
    text = " ".join([decision_sentence(pred), *sentences])
    # contrôle global en plus (contradictions entre phrases, ex. « pas d'épargne » ailleurs dans le texte)
    whole = check_fidelity(text, pred["top3"])
    result.contradictions = sorted(set(result.contradictions) | set(whole.contradictions))
    result.ok = not (result.missing or result.wrong_direction or result.contradictions or result.structure)
    return text, result




@dataclass
class Narration:
    text: str
    source: str  # "llm" | "fallback" | "fallback_fidelity"
    llm_model: str | None = None
    fidelity: dict | None = None  # résultat du contrôle si un texte LLM a été généré
    reason: str | None = None  # cause du secours

    def as_log(self) -> dict:
        return {"source": self.source, "llm_model": self.llm_model, "fidelity": self.fidelity, "reason": self.reason}


class OllamaNarrator:
    def __init__(
        self,
        url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        enabled: bool | None = None,
    ) -> None:
        # 127.0.0.1 : sous Windows, « localhost » essaie d'abord IPv6 (::1) → ~2 s de plus par appel
        self.url = (url or os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.preferred = model or os.getenv("OLLAMA_MODEL")
        # LLM_TIMEOUT_S : 8 s par défaut (CI, prod) ; 60 s pour la démo sur CPU (scripts/demo_llm.ps1)
        self.timeout = timeout if timeout is not None else float(os.getenv("LLM_TIMEOUT_S", "8"))
        self.enabled = enabled if enabled is not None else os.getenv("LLM_ENABLED", "1") not in {"0", "false", "no"}
        self._cache: tuple[float, list[str] | None] | None = None
        self._lock = threading.Lock()
        self.stats = {"requests": 0, "llm_generated": 0, "fidelity_passed": 0, "fidelity_failed": 0,
                      "fallback_unavailable": 0, "fallback_error": 0}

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

    def fidelity_rate(self) -> float | None:
        """Part des textes LLM générés qui passent le contrôle de fidélité (None si aucun)."""
        n = self.stats["fidelity_passed"] + self.stats["fidelity_failed"]
        return self.stats["fidelity_passed"] / n if n else None

    def status(self) -> dict:
        models = self.available_models()
        return {
            "enabled": self.enabled,
            "available": models is not None,
            "url": self.url,
            "model": self.choose_model(models) if models is not None else None,
            "installed_models": models or [],
            "timeout_s": self.timeout,
            "stats": dict(self.stats),
            "fidelity_rate": self.fidelity_rate(),
        }

    # --- génération
    def _generate(self, prompt: str, model: str, temperature: float = TEMPERATURE,
                  num_predict: int = NUM_PREDICT, fmt: dict | str | None = None,
                  stop: list[str] | None = None) -> str:
        options = {"temperature": temperature, "num_predict": num_predict, "seed": 42}
        if stop:
            options["stop"] = stop
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "30m",  # garde le modèle en mémoire entre deux demandes
            "options": options,
        }
        if fmt is not None:
            payload["format"] = fmt  # sortie structurée (schéma JSON)
        r = httpx.post(f"{self.url}/api/generate", json=payload, timeout=httpx.Timeout(self.timeout, connect=1.0))
        r.raise_for_status()
        return " ".join(r.json().get("response", "").split()).strip("«»\"' ")

    def _count(self, key: str) -> None:
        with self._lock:
            self.stats[key] += 1

    def narrate(self, pred: dict) -> Narration:
        """Texte LLM s'il est disponible, à l'heure et fidèle au top-3 ; sinon texte de secours."""
        self._count("requests")
        models = self.available_models()
        if models is None:
            self._count("fallback_unavailable")
            return Narration(fallback_text(pred), "fallback", reason="llm_indisponible")
        model = self.choose_model(models)
        try:
            raw = self._generate(build_prompt(pred), model, fmt=RESPONSE_SCHEMA)
        except (httpx.HTTPError, ValueError) as exc:
            self._count("fallback_error")
            return Narration(fallback_text(pred), "fallback", reason=f"erreur_llm:{type(exc).__name__}")
        if not 20 <= len(raw) <= 1500:
            self._count("fallback_error")
            return Narration(fallback_text(pred), "fallback", reason="reponse_vide_ou_trop_longue")
        self._count("llm_generated")
        text, fidelity = compose(pred, raw)
        if not fidelity.ok:
            self._count("fidelity_failed")
            return Narration(fallback_text(pred), "fallback_fidelity", model, fidelity.as_dict(), "fidelite")
        self._count("fidelity_passed")
        return Narration(text, "llm", model, fidelity.as_dict())
