"""Contrôle de fidélité d'un texte généré par le LLM vis-à-vis du top-3 SHAP.

Règles (heuristiques, volontairement strictes) :
1. chaque variable du top-3 est mentionnée (libellé, synonyme prévu ou valeur saisie catégorielle) ;
2. son sens est correct : le premier verbe de sens (augmente / diminue…) qui suit la mention dans la même
   phrase — à défaut le plus proche qui la précède — doit correspondre au signe de la contribution SHAP.
   « Votre épargne et la courte durée réduisent le risque » attribue donc « réduisent » aux deux variables.
Le texte est normalisé (minuscules, sans accents) avant comparaison.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

SYNONYMS: dict[str, list[str]] = {
    "checking_status": ["compte courant", "solde du compte", "solde"],
    "credit_history": ["historique", "antecedents de credit", "remboursements passes"],
    "purpose": ["objet du credit", "objet", "finalite", "but du credit", "motif"],
    "savings_status": ["epargne", "economies"],
    "employment": ["anciennete dans l'emploi", "anciennete professionnelle", "emploi actuel", "anciennete"],
    "other_parties": ["garant", "co-emprunteur", "coemprunteur", "codebiteur"],
    "property_magnitude": ["patrimoine", "propriete", "biens", "immobilier"],
    "other_payment_plans": ["autres credits", "autre credit", "credits en cours", "plans de paiement"],
    "housing": ["logement", "proprietaire", "locataire"],
    "job": ["categorie d'emploi", "emploi", "metier", "profession", "qualification"],
    "own_telephone": ["telephone"],
    "duration": ["duree"],
    "credit_amount": ["montant"],
    "installment_commitment": ["taux d'effort", "mensualite", "part du revenu"],
    "residence_since": ["domicile", "residence"],
    "age": ["age"],
    "existing_credits": ["nombre de credits", "credits existants", "credits dans la banque"],
    "num_dependents": ["personnes a charge", "a charge", "dependants"],
}

INCREASE = ("augment", "accroi", "aggrav", "hausse", "penalis", "defavorabl", "alourd")
DECREASE = ("diminu", "redui", "reduis", "baiss", "attenu", "favorabl", "allege", "rassur")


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

    def as_dict(self) -> dict:
        return {"ok": self.ok, "missing": self.missing, "wrong_direction": self.wrong_direction}


def _mention(text: str, factor: dict) -> int | None:
    """Position de la première mention de la variable (synonymes + valeur catégorielle), sinon None."""
    terms = list(SYNONYMS.get(factor["feature"], []))
    if isinstance(factor.get("value"), str) and len(factor["value"]) > 3:
        terms.append(normalize(factor["value"]))
    positions = [m.start() for t in terms for m in re.finditer(rf"(?<!\w){re.escape(t)}", text)]
    return min(positions) if positions else None


def check_fidelity(text: str, top3: list[dict]) -> FidelityResult:
    norm = normalize(text)
    sentences = [(m.start(), m.end()) for m in re.finditer(r"[^.!?;]+", norm)]
    words = [(m.start(), m.group()) for m in re.finditer(r"[a-z]+", norm)]  # « l'augmente » → « augmente »
    result = FidelityResult(ok=True)
    for f in top3:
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
    result.ok = not result.missing and not result.wrong_direction
    return result
