"""Chargement du German Credit (OpenML credit-g) et découpage train / validation / test."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from credit_xai.config import DATA_DIR, SEED

TARGET_POSITIVE = "bad"  # classe positive = défaut

ALL_CATEGORICAL = [
    "checking_status", "credit_history", "purpose", "savings_status", "employment",
    "personal_status", "other_parties", "property_magnitude", "other_payment_plans",
    "housing", "job", "own_telephone", "foreign_worker",
]
NUMERIC = [
    "duration", "credit_amount", "installment_commitment", "residence_since",
    "age", "existing_credits", "num_dependents",
]
ALL_FEATURES = ALL_CATEGORICAL + NUMERIC

# Conception responsable : attributs sensibles exclus du modèle (sexe/situation familiale, nationalité).
# Ils restent dans les données chargées pour mesurer l'effet de leur retrait (CV avec / sans).
SENSITIVE = ["personal_status", "foreign_worker"]
CATEGORICAL = [c for c in ALL_CATEGORICAL if c not in SENSITIVE]
FEATURES = CATEGORICAL + NUMERIC  # entrées du modèle, ordre des colonnes encodées et des valeurs SHAP


def normalize(df: pd.DataFrame, features: list[str] = FEATURES) -> pd.DataFrame:
    """Schéma canonique : colonnes `features` (les autres sont ignorées), catégorielles en str, numériques en float."""
    out = df[features].copy()
    for col in features:
        out[col] = out[col].astype(str) if col in ALL_CATEGORICAL else out[col].astype("float64")
    return out


def load_credit() -> tuple[pd.DataFrame, pd.Series]:
    """Renvoie X (toutes les variables, y compris sensibles, schéma canonique) et y (1 = défaut 'bad')."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ds = fetch_openml("credit-g", version=1, as_frame=True, data_home=str(DATA_DIR))
    X = normalize(ds.data, ALL_FEATURES)
    y = (ds.target.astype(str) == TARGET_POSITIVE).astype(int).rename("default")
    return X, y


@dataclass
class Split:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def split(X: pd.DataFrame, y: pd.Series, seed: int = SEED) -> Split:
    """60 / 20 / 20 stratifié."""
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed
    )
    return Split(X_train, X_val, X_test, y_train, y_val, y_test)
