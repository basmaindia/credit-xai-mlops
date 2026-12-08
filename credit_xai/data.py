"""Chargement du German Credit (OpenML credit-g) et découpage train / validation / test."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from credit_xai.config import DATA_DIR, SEED

TARGET_POSITIVE = "bad"  # classe positive = défaut

CATEGORICAL = [
    "checking_status", "credit_history", "purpose", "savings_status", "employment",
    "personal_status", "other_parties", "property_magnitude", "other_payment_plans",
    "housing", "job", "own_telephone", "foreign_worker",
]
NUMERIC = [
    "duration", "credit_amount", "installment_commitment", "residence_since",
    "age", "existing_credits", "num_dependents",
]
FEATURES = CATEGORICAL + NUMERIC  # ordre des colonnes après encodage (et des valeurs SHAP)


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Schéma canonique des entrées : catégorielles en str, numériques en float, colonnes dans FEATURES."""
    out = df[FEATURES].copy()
    for col in CATEGORICAL:
        out[col] = out[col].astype(str)
    for col in NUMERIC:
        out[col] = out[col].astype("float64")
    return out


def load_credit() -> tuple[pd.DataFrame, pd.Series]:
    """Renvoie X (schéma canonique) et y (1 = défaut / 'bad', 0 = 'good')."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ds = fetch_openml("credit-g", version=1, as_frame=True, data_home=str(DATA_DIR))
    X = normalize(ds.data)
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
