"""Bonus XAI + GenAI : reformulation du top-3 SHAP en français par un LLM local (Ollama), avec secours.

Le LLM ne reçoit que la décision, la probabilité et le top-3 SHAP, déjà rédigé en libellés métier avec le sens de
chaque facteur (« - pas de compte courant : DIMINUE le risque »), plus un exemple du cas difficile (facteur qui
diminue le risque d'une demande refusée) ; température 0. Il reformule, il ne décide rien.
Si Ollama est désactivé, absent, lent (timeout court) ou renvoie une réponse inexploitable, on renvoie un texte
de secours déterministe construit à partir des mêmes éléments. Un texte LLM qui ne cite pas les 3 facteurs
avec le bon sens (contrôle de fidélité) est aussi remplacé par le secours (source « fallback_fidelity »).
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

import httpx

from credit_xai.fidelity import check_fidelity
from credit_xai.phrasing import describe

DEFAULT_MODEL = "llama3.2"
TEMPERATURE = 0.0  # déterministe : un même dossier reçoit toujours le même texte
NUM_PREDICT = 200
# un seul paragraphe : on coupe avant toute liste, note ou second paragraphe (llama3.2 recopiait le prompt)
STOP = ["\n\n", "\n-", " : - ", "Note :", "Note:", "Remarque"]


def _pct(x: float, digits: int = 0) -> str:
    return f"{x * 100:.{digits}f} %".replace(".", ",")


def factor_phrase(f: dict) -> str:
    """Libellé métier de la valeur (« pas de compte courant »), cf. credit_xai.phrasing."""
    return describe(f["feature"], f["value"])


def fallback_text(pred: dict) -> str:
    """Texte déterministe : décision, probabilité vs seuil, top-3 en libellés métier avec sens de l'effet."""
    verdict = "refusée" if pred["decision"] == "refus" else "acceptée"
    factors = " ; ".join(f"{factor_phrase(f)}, qui {f['effect']}" for f in pred["top3"])
    return (
        f"Demande {verdict} : probabilité de défaut estimée à {_pct(pred['probability'])} "
        f"pour un seuil de {_pct(pred['threshold'], 1)}. Principaux facteurs : {factors}."
    )


def _case(decision: str, probability: str, threshold: str, factors: list[tuple[str, str]]) -> str:
    lines = "\n".join(f"- {phrase} : {effect.upper().replace(' LE RISQUE', '')} le risque"
                      for phrase, effect in factors)
    return f"Décision : demande {decision}, risque de défaut estimé à {probability} (seuil de refus : {threshold}).\n" \
           f"Facteurs, du plus important au moins important :\n{lines}\n"


# Exemple (few-shot) du cas que llama3.2 ratait : un facteur qui DIMINUE le risque d'une demande refusée.
FEW_SHOT = (
    _case("refusée", "41 %", "16,7 %", [("durée du crédit de 36 mois", "augmente le risque"),
                                         ("pas d'épargne connue", "augmente le risque"),
                                         ("propriétaire de son logement", "diminue le risque")])
    + "Texte : Votre demande est refusée, car le risque de défaut est estimé à 41 %, au-dessus du seuil de 16,7 %. "
    "La durée du crédit de 36 mois augmente le risque et l'absence d'épargne connue augmente aussi le risque, "
    "tandis que le fait d'être propriétaire de votre logement diminue le risque.\n"
)


def build_prompt(pred: dict) -> str:
    # pas de contributions chiffrées : le LLM les recopiait (log-odds incompréhensibles pour un client) ;
    # valeurs en libellés métier : les codes bruts (« no checking ») étaient mal interprétés
    verdict = "refusée" if pred["decision"] == "refus" else "acceptée"
    case = _case(verdict, _pct(pred["probability"]), _pct(pred["threshold"], 1),
                 [(factor_phrase(f), f["effect"]) for f in pred["top3"]])
    return (
        "Tu expliques une décision de crédit à un client, en français, de façon claire et neutre.\n"
        "Consignes :\n"
        "1. Commence par « Votre demande est acceptée » ou « Votre demande est refusée », puis le risque estimé.\n"
        "2. Reprends TOUS les facteurs fournis, dans l'ordre, sans en oublier ni en ajouter aucun.\n"
        "3. Pour chaque facteur, écris explicitement « augmente le risque » ou « diminue le risque », exactement "
        "comme indiqué ; n'inverse jamais un sens.\n"
        "4. Un facteur peut DIMINUER le risque même si la demande est refusée (et l'AUGMENTER même si elle est "
        "acceptée) : dis-le tel quel. Utilise « tandis que » seulement avant un facteur de sens opposé au "
        "précédent.\n"
        "5. Reprends la description de chaque facteur telle quelle, négations comprises (« pas de compte "
        "courant » signifie que le client n'a pas de compte : ne parle ni de son compte ni de son solde) ; "
        "n'invente aucun chiffre ni commentaire ; pas de conseil ; un seul paragraphe de 2 ou 3 phrases, "
        "sans liste.\n\n"
        f"Exemple\n{FEW_SHOT}\n"
        f"À toi\n{case}Texte :"
    )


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
                  num_predict: int = NUM_PREDICT) -> str:
        r = httpx.post(
            f"{self.url}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "keep_alive": "30m",  # garde le modèle en mémoire entre deux demandes
                "options": {"temperature": temperature, "num_predict": num_predict, "seed": 42, "stop": STOP},
            },
            timeout=httpx.Timeout(self.timeout, connect=1.0),
        )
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
            text = self._generate(build_prompt(pred), model)
        except (httpx.HTTPError, ValueError) as exc:
            self._count("fallback_error")
            return Narration(fallback_text(pred), "fallback", reason=f"erreur_llm:{type(exc).__name__}")
        if not 20 <= len(text) <= 1000:
            self._count("fallback_error")
            return Narration(fallback_text(pred), "fallback", reason="reponse_vide_ou_trop_longue")
        self._count("llm_generated")
        fidelity = check_fidelity(text, pred["top3"])
        if not fidelity.ok:
            self._count("fidelity_failed")
            return Narration(fallback_text(pred), "fallback_fidelity", model, fidelity.as_dict(), "fidelite")
        self._count("fidelity_passed")
        return Narration(text, "llm", model, fidelity.as_dict())
