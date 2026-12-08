"""Pipeline encodeur + XGBoost.

Encodage ordinal (une colonne par variable d'origine) : une valeur SHAP par variable métier, top-3 lisible
et PSI par variable direct. Les arbres gèrent bien l'ordre arbitraire des modalités.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBClassifier

from credit_xai.config import SEED, XGB_PARAMS
from credit_xai.data import CATEGORICAL, NUMERIC


def build_pipeline(
    params: dict | None = None,
    seed: int = SEED,
    categorical: list[str] = CATEGORICAL,
    numeric: list[str] = NUMERIC,
) -> Pipeline:
    """Les colonnes non listées (dont les attributs sensibles) sont ignorées (remainder='drop')."""
    encoder = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1),
                categorical,
            ),
            ("num", "passthrough", numeric),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    clf = XGBClassifier(**(params or XGB_PARAMS), random_state=seed, n_jobs=1)
    return Pipeline([("prep", encoder), ("clf", clf)])
