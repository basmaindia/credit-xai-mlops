"""Schémas Pydantic de l'API : 18 variables d'entrée (sans attributs sensibles), réponses."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Modalités du German Credit (OpenML credit-g v1) ; toute autre valeur → 422.
CheckingStatus = Literal["<0", "0<=X<200", ">=200", "no checking"]
CreditHistory = Literal[
    "no credits/all paid", "all paid", "existing paid", "delayed previously", "critical/other existing credit"
]
Purpose = Literal[
    "new car", "used car", "furniture/equipment", "radio/tv", "domestic appliance", "repairs",
    "education", "retraining", "business", "other",
]
SavingsStatus = Literal["<100", "100<=X<500", "500<=X<1000", ">=1000", "no known savings"]
Employment = Literal["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"]
OtherParties = Literal["none", "co applicant", "guarantor"]
PropertyMagnitude = Literal["real estate", "life insurance", "car", "no known property"]
OtherPaymentPlans = Literal["bank", "stores", "none"]
Housing = Literal["rent", "own", "for free"]
Job = Literal["unemp/unskilled non res", "unskilled resident", "skilled", "high qualif/self emp/mgmt"]
OwnTelephone = Literal["none", "yes"]

FEATURE_LABELS = {
    "checking_status": "solde du compte courant",
    "credit_history": "historique de crédit",
    "purpose": "objet du crédit",
    "savings_status": "épargne",
    "employment": "ancienneté dans l'emploi",
    "other_parties": "co-emprunteur ou garant",
    "property_magnitude": "patrimoine",
    "other_payment_plans": "autres crédits en cours",
    "housing": "logement",
    "job": "catégorie d'emploi",
    "own_telephone": "téléphone enregistré",
    "duration": "durée du crédit (mois)",
    "credit_amount": "montant du crédit",
    "installment_commitment": "taux d'effort (mensualité / revenu, 1 à 4)",
    "residence_since": "ancienneté au domicile (1 à 4)",
    "age": "âge",
    "existing_credits": "nombre de crédits dans la banque",
    "num_dependents": "personnes à charge",
}

EXAMPLE_APPLICATION = {
    "checking_status": "<0",
    "duration": 6,
    "credit_history": "critical/other existing credit",
    "purpose": "radio/tv",
    "credit_amount": 1169,
    "savings_status": "no known savings",
    "employment": ">=7",
    "installment_commitment": 4,
    "other_parties": "none",
    "residence_since": 4,
    "property_magnitude": "real estate",
    "age": 67,
    "other_payment_plans": "none",
    "housing": "own",
    "existing_credits": 2,
    "job": "skilled",
    "num_dependents": 1,
    "own_telephone": "yes",
}


def _application_schema_extra(schema: dict) -> None:
    """Schéma OpenAPI : exemple + titres en français (Swagger et interface de démo les affichent)."""
    schema["examples"] = [EXAMPLE_APPLICATION]
    for name, prop in schema.get("properties", {}).items():
        if name in FEATURE_LABELS:
            prop["title"] = FEATURE_LABELS[name][0].upper() + FEATURE_LABELS[name][1:]


class CreditApplication(BaseModel):
    """Dossier de crédit. `personal_status` et `foreign_worker` sont refusés (attributs sensibles exclus)."""

    model_config = ConfigDict(extra="forbid", json_schema_extra=_application_schema_extra)

    checking_status: CheckingStatus
    duration: int = Field(ge=1, le=120, description="Durée en mois")
    credit_history: CreditHistory
    purpose: Purpose
    credit_amount: float = Field(gt=0, le=1_000_000, description="Montant (DM)")
    savings_status: SavingsStatus
    employment: Employment
    installment_commitment: int = Field(ge=1, le=4)
    other_parties: OtherParties
    residence_since: int = Field(ge=1, le=4)
    property_magnitude: PropertyMagnitude
    age: int = Field(ge=18, le=100)
    other_payment_plans: OtherPaymentPlans
    housing: Housing
    existing_credits: int = Field(ge=1, le=10)
    job: Job
    num_dependents: int = Field(ge=0, le=10)
    own_telephone: OwnTelephone


Effect = Literal["augmente le risque", "diminue le risque"]


class Factor(BaseModel):
    feature: str
    label: str
    value: str | float = Field(description="Valeur saisie")
    contribution: float = Field(description="Valeur SHAP (log-odds de défaut)")
    effect: Effect


class PredictionResponse(BaseModel):
    prediction_id: str
    probability: float = Field(description="Probabilité de défaut")
    decision: Literal["refus", "accord"]
    threshold: float
    base_value: float = Field(description="Valeur de base SHAP (log-odds)")
    top3: list[Factor]
    shap_values: dict[str, float] = Field(description="SHAP de toutes les variables : base + somme = logit(proba)")
    model_version: str
    run_id: str


class ExplanationResponse(PredictionResponse):
    text: str
    source: Literal["llm", "fallback", "fallback_fidelity"] = Field(
        description="llm : texte généré et fidèle ; fallback : LLM indisponible/lent/en erreur ; "
        "fallback_fidelity : texte LLM rejeté (facteur oublié, sens erroné ou valeur contredite)"
    )
    llm_model: str | None = None
    fidelity: dict | None = Field(default=None, description="Contrôle de fidélité du texte LLM (si généré)")


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_uri: str
    model_version: str
    run_id: str
    threshold: float
    model_explainer_match: bool
    checks: dict[str, bool]
    ollama: dict
