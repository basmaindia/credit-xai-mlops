"""Contrôle de fidélité d'un texte généré par le LLM vis-à-vis du top-3 SHAP.

Règles (heuristiques, volontairement strictes) :
1. chaque variable du top-3 est mentionnée (libellé, synonyme prévu, valeur saisie catégorielle ou libellé
   métier de la valeur, cf. `credit_xai.phrasing`) ;
2. son sens est correct : le premier verbe de sens (augmente / diminue…) qui suit la mention dans la même
   phrase — à défaut le plus proche qui la précède — doit correspondre au signe de la contribution SHAP.
   « Votre épargne et la courte durée réduisent le risque » attribue donc « réduisent » aux deux variables ;
3. le texte ne contredit pas la valeur saisie : pas de « solde » pour un client sans compte courant (et une
   négation est exigée : « pas de compte courant »), pas
   d'« épargne importante » sans épargne connue… (`phrasing.CONTRADICTIONS`).
Le texte est normalisé (minuscules, sans accents) avant comparaison.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from credit_xai.phrasing import CONTRADICTIONS, REQUIRED, describe

SYNONYMS: dict[str, list[str]] = {
    "checking_status": ["compte courant", "solde du compte", "solde"],
    "credit_history": ["historique", "antecedents de credit", "remboursements passes", "retards de paiement"],
    "purpose": ["objet du credit", "objet", "finalite", "but du credit", "motif", "vehicule", "voiture"],
    "savings_status": ["epargne", "economies"],
    "employment": ["anciennete dans l'emploi", "anciennete professionnelle", "emploi actuel", "anciennete",
                   "sans emploi"],
    "other_parties": ["garant", "co-emprunteur", "coemprunteur", "codebiteur"],
    "property_magnitude": ["patrimoine", "propriete", "biens", "immobilier"],
    "other_payment_plans": ["autres credits", "autre credit", "credits en cours", "plans de paiement"],
    "housing": ["logement", "proprietaire", "locataire", "loge gratuitement"],
    "job": ["categorie d'emploi", "emploi", "metier", "profession", "qualification"],
    "own_telephone": ["telephone"],
    "duration": ["duree"],
    "credit_amount": ["montant"],
    "installment_commitment": ["taux d'effort", "mensualite", "part du revenu"],
    "residence_since": ["domicile", "residence"],
    "age": ["age"],
    "existing_credits": ["nombre de credits", "credits existants", "credits dans la banque", "dans cette banque",
                         "credits deja ouverts", "credit deja ouvert"],
    "num_dependents": ["personnes a charge", "personne a charge", "a charge", "dependants"],
}

INCREASE = ("augment", "accroi", "aggrav", "hausse", "penalis", "defavorabl", "alourd")
DECREASE = ("dimin", "redui", "reduis", "baiss", "attenu", "favorabl", "allege", "rassur")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c)).replace("’", "'")


def _direction(word: str) -> str | None:
    if word.startswith(INCREASE):  # tester INCREASE d'abord : « défavorable » contient « favorable »
        return "augmente le risque"
    if word.startswith(DECREASE):
        return "diminue le risque"
    return None


@dataclass
class FidelityResult:
    ok: bool
    missing: list[str] = field(default_factory=list)
    wrong_direction: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"ok": self.ok, "missing": self.missing, "wrong_direction": self.wrong_direction,
                "contradictions": self.contradictions}


def _terms(factor: dict) -> list[str]:
    terms = list(SYNONYMS.get(factor["feature"], []))
    if isinstance(factor.get("value"), str):
        if len(factor["value"]) > 3:
            terms.append(normalize(factor["value"]))
        phrase = normalize(describe(factor["feature"], factor["value"]))
        terms += [phrase, phrase.removeprefix("objet du credit : ")]
    return terms


def _mention(text: str, factor: dict) -> int | None:
    """Position de la première mention de la variable, sinon None."""
    positions = [m.start() for t in _terms(factor) for m in re.finditer(rf"(?<!\w){re.escape(t)}", text)]
    return min(positions) if positions else None


def contradicts(text: str, factor: dict) -> bool:
    """Le texte (normalisé) contredit-il la valeur saisie : formulation interdite, ou négation requise absente ?"""
    value = factor.get("value")
    patterns = CONTRADICTIONS.get(factor["feature"], {}).get(value, [])
    required = REQUIRED.get(factor["feature"], {}).get(value)
    return any(re.search(p, text) for p in patterns) or bool(required and not re.search(required, text))


def check_fidelity(text: str, top3: list[dict], check_values: bool = True) -> FidelityResult:
    """`check_values=False` : contrôle d'origine (mention + sens), utilisé pour la mesure « avant »."""
    norm = normalize(text)
    sentences = [(m.start(), m.end()) for m in re.finditer(r"[^.!?;]+", norm)]
    words = [(m.start(), m.group()) for m in re.finditer(r"[a-z]+", norm)]  # « l'augmente » → « augmente »
    result = FidelityResult(ok=True)
    for f in top3:
        if check_values and contradicts(norm, f):
            result.contradictions.append(f["feature"])
        pos = _mention(norm, f)
        if pos is None:
            result.missing.append(f["feature"])
            continue
        start, end = next(((s, e) for s, e in sentences if s <= pos < e), (0, len(norm)))
        after = [d for p, w in words if pos <= p < end and (d := _direction(w))]
        before = [d for p, w in words if start <= p < pos and (d := _direction(w))]
        found = after[0] if after else (before[-1] if before else None)
        if found != f["effect"]:
            result.wrong_direction.append(f["feature"])
    result.ok = not result.missing and not result.wrong_direction and not result.contradictions
    return result
