"""Libellés métier : chaque valeur codée du German Credit traduite en phrase claire pour un client.

Le LLM reçoit ces phrases au lieu des codes bruts (« no checking », « <0 », « critical/other existing credit »),
qu'il interprétait mal (« votre solde du compte courant réduit le risque » pour un client sans compte courant).
Le texte de secours et le contrôle de fidélité utilisent les mêmes phrases.

CONTRADICTIONS liste, pour une valeur donnée, des formulations qui la contredisent (texte normalisé : minuscules,
sans accents) : un texte qui parle du « solde » d'un compte qui n'existe pas est rejeté.
Montants en DM (Deutsche Mark), la devise du jeu de données.
"""
from __future__ import annotations

CATEGORY_PHRASES: dict[str, dict[str, str]] = {
    "checking_status": {
        "<0": "compte courant débiteur",
        "0<=X<200": "solde du compte courant entre 0 et 200 DM",
        ">=200": "solde du compte courant d'au moins 200 DM",
        "no checking": "pas de compte courant",
    },
    "credit_history": {
        "no credits/all paid": "aucun crédit antérieur, ou tous remboursés",
        "all paid": "crédits dans cette banque tous remboursés",
        "existing paid": "crédits en cours remboursés sans incident jusqu'ici",
        "delayed previously": "retards de paiement par le passé",
        "critical/other existing credit": "historique de crédit signalé critique ou crédits dans d'autres banques",
    },
    "purpose": {
        "new car": "objet du crédit : une voiture neuve",
        "used car": "objet du crédit : une voiture d'occasion",
        "furniture/equipment": "objet du crédit : du mobilier ou de l'équipement",
        "radio/tv": "objet du crédit : une radio ou une télévision",
        "domestic appliance": "objet du crédit : de l'électroménager",
        "repairs": "objet du crédit : des réparations",
        "education": "objet du crédit : des études",
        "retraining": "objet du crédit : une reconversion professionnelle",
        "business": "objet du crédit : une activité professionnelle",
        "other": "objet du crédit : autre",
    },
    "savings_status": {
        "<100": "épargne inférieure à 100 DM",
        "100<=X<500": "épargne entre 100 et 500 DM",
        "500<=X<1000": "épargne entre 500 et 1 000 DM",
        ">=1000": "épargne d'au moins 1 000 DM",
        "no known savings": "pas d'épargne connue",
    },
    "employment": {
        "unemployed": "sans emploi",
        "<1": "moins d'un an d'ancienneté dans l'emploi actuel",
        "1<=X<4": "entre 1 et 4 ans d'ancienneté dans l'emploi actuel",
        "4<=X<7": "entre 4 et 7 ans d'ancienneté dans l'emploi actuel",
        ">=7": "au moins 7 ans d'ancienneté dans l'emploi actuel",
    },
    "other_parties": {
        "none": "ni co-emprunteur ni garant",
        "co applicant": "présence d'un co-emprunteur",
        "guarantor": "présence d'un garant",
    },
    "property_magnitude": {
        "real estate": "patrimoine immobilier",
        "life insurance": "patrimoine sous forme d'assurance-vie",
        "car": "patrimoine sous forme de voiture ou d'autres biens",
        "no known property": "aucun patrimoine connu",
    },
    "other_payment_plans": {
        "bank": "autres crédits en cours auprès d'une autre banque",
        "stores": "autres crédits en cours auprès de magasins",
        "none": "aucun autre crédit en cours ailleurs",
    },
    "housing": {
        "rent": "locataire de son logement",
        "own": "propriétaire de son logement",
        "for free": "logé gratuitement",
    },
    "job": {
        "unemp/unskilled non res": "sans emploi ou emploi non qualifié (non résident)",
        "unskilled resident": "emploi non qualifié",
        "skilled": "emploi qualifié",
        "high qualif/self emp/mgmt": "cadre, indépendant ou emploi très qualifié",
    },
    "own_telephone": {
        "none": "pas de téléphone enregistré",
        "yes": "téléphone enregistré",
    },
}


def _int(v) -> str:
    return f"{int(round(float(v))):,}".replace(",", " ")


NUMERIC_PHRASES = {
    "duration": lambda v: f"durée du crédit de {_int(v)} mois",
    "credit_amount": lambda v: f"montant du crédit de {_int(v)} DM",
    "installment_commitment": lambda v: f"taux d'effort de niveau {_int(v)} sur 4 (part du revenu consacrée aux "
                                        "mensualités)",
    "residence_since": lambda v: f"ancienneté au domicile de niveau {_int(v)} sur 4",
    "age": lambda v: f"âge de {_int(v)} ans",
    "existing_credits": lambda v: (f"{_int(v)} crédit déjà ouvert dans cette banque" if float(v) < 2
                                   else f"{_int(v)} crédits déjà ouverts dans cette banque"),
    "num_dependents": lambda v: (f"{_int(v)} personne à charge" if float(v) < 2
                                 else f"{_int(v)} personnes à charge"),
}


def describe(feature: str, value) -> str:
    """Phrase métier pour une variable et sa valeur saisie (repli : « variable = valeur »)."""
    if feature in CATEGORY_PHRASES and value in CATEGORY_PHRASES[feature]:
        return CATEGORY_PHRASES[feature][value]
    if feature in NUMERIC_PHRASES and not isinstance(value, str):
        return NUMERIC_PHRASES[feature](value)
    return f"{feature} = {value}"


# Formulations interdites (expressions régulières sur le texte normalisé) quand la variable a cette valeur.
_NO_ACCOUNT = [r"pas de compte", r"aucun compte", r"absence de compte", r"sans compte"]
_NEGATIVE = [r"debiteur", r"negati", r"decouvert", r"dans le rouge"]
_BIG_SAVINGS = [r"epargne (importante|elevee|consequente|solide|confortable|significative)",
                r"(importante|bonne|solide) epargne", r"economies (importantes|consequentes)"]
_NO_SAVINGS = [r"pas d'epargne", r"aucune epargne", r"absence d'epargne", r"sans epargne",
               r"(faible|petite|peu d') ?epargne", r"epargne (faible|limitee|insuffisante|modeste)"]
def _absent(thing: str) -> str:
    """Négation proche de `thing` : « pas de compte courant », « l'absence d'épargne », « n'avez pas de… »."""
    neg = (r"pas|aucun|aucune|absence|sans|ni|non-existence|inexistence|non[- ]presence|n'avez|n'ayez|n'a|n'avoir"
           r"|ne possedez|ne disposez")
    return rf"\b({neg})\b[^.;:]{{0,30}}{thing}"


# Pour une valeur « absence de… », le texte DOIT contenir une négation : sans elle, « le fait d'avoir un compte
# courant diminue le risque » passerait pour un client qui n'en a pas.
REQUIRED: dict[str, dict[str, str]] = {
    "checking_status": {"no checking": _absent("compte")},
    "savings_status": {"no known savings": _absent("epargne")},
    "property_magnitude": {"no known property": _absent("(patrimoine|bien)")},
    "other_payment_plans": {"none": _absent("credit")},
    "other_parties": {"none": _absent("(garant|co-?emprunteur)")},
    "employment": {"unemployed": r"(sans emploi|pas d'emploi|aucun emploi|chomage|absence d'emploi)"},
    "own_telephone": {"none": _absent("telephone")},
}

_DELAYS = r"(?<!sans )(?<!aucun )(?<!pas de )\bretards?\b"  # « sans retard » ne contredit pas
CONTRADICTIONS: dict[str, dict[str, list[str]]] = {
    "checking_status": {
        "no checking": [r"\bsolde", r"debit", r"decouvert", r"negati", r"votre compte courant",
                        r"(avoir|posseder|possedez|disposer|disposez d') un compte courant"],
        "<0": [*_NO_ACCOUNT, r"solde (positif|eleve|important|confortable|crediteur)"],
        "0<=X<200": [*_NO_ACCOUNT, *_NEGATIVE, r"(absence|pas) de solde"],
        ">=200": [*_NO_ACCOUNT, *_NEGATIVE, r"(absence|pas) de solde"],
    },
    "savings_status": {
        "no known savings": _BIG_SAVINGS,
        "<100": _BIG_SAVINGS,
        "100<=X<500": [r"pas d'epargne", r"aucune epargne", r"absence d'epargne", r"sans epargne"],
        "500<=X<1000": [r"pas d'epargne", r"aucune epargne", r"absence d'epargne", r"sans epargne"],
        ">=1000": _NO_SAVINGS,
    },
    "credit_history": {
        "no credits/all paid": [_DELAYS],
        "all paid": [_DELAYS, r"aucun credit anterieur"],
        "existing paid": [_DELAYS, r"aucun credit anterieur"],
        "delayed previously": [r"sans (retard|incident)", r"aucun (retard|incident)", r"aucun credit anterieur"],
        "critical/other existing credit": [r"aucun credit anterieur", r"sans (retard|incident)",
                                           r"(bon|excellent|irreprochable) historique",
                                           r"historique (irreprochable|sans incident|exemplaire)"],
    },
    "other_payment_plans": {
        "none": [r"\bvos autres credits", r"autres credits en cours aupres"],
        "bank": [r"aucun autre credit", r"pas d'autres? credits?", r"absence d'autres? credits?",
                 r"sans autre credit"],
        "stores": [r"aucun autre credit", r"pas d'autres? credits?", r"absence d'autres? credits?",
                   r"sans autre credit"],
    },
    "other_parties": {
        "none": [r"\bvotre (garant|co-?emprunteur)", r"presence d'un (garant|co-?emprunteur)"],
        "co applicant": [r"(sans|aucun|pas de) (garant|co-?emprunteur)"],
        "guarantor": [r"(sans|aucun|pas de) (garant|co-?emprunteur)"],
    },
    "housing": {
        "own": [r"locataire", r"loge gratuitement"],
        "rent": [r"proprietaire de (votre|son) logement", r"loge gratuitement"],
        "for free": [r"locataire", r"proprietaire de (votre|son) logement"],
    },
    "property_magnitude": {
        "no known property": [r"votre (bien immobilier|patrimoine (important|immobilier))",
                              r"patrimoine (important|immobilier)"],
        "real estate": [r"aucun (bien|patrimoine)", r"pas de (bien|patrimoine)", r"absence de patrimoine"],
    },
    "employment": {
        "unemployed": [r"anciennete (importante|elevee|longue)", r"(longue|grande) anciennete",
                       r"votre emploi actuel"],
        "<1": [r"anciennete (importante|elevee|longue)", r"(longue|grande) anciennete", r"sans emploi"],
        ">=7": [r"sans emploi", r"(faible|courte) anciennete", r"anciennete (faible|courte)"],
    },
    "own_telephone": {
        "none": [r"votre telephone enregistre"],
        "yes": [r"pas de telephone", r"aucun telephone", r"sans telephone"],
    },
}
