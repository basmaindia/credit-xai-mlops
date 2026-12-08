"""Constantes et chemins du projet. Les valeurs peuvent être surchargées par variables d'environnement."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
LOG_DIR = ROOT / "logs"

# MLflow : backend SQLite local, artefacts dans ./mlruns (pas de serveur nécessaire)
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
ARTIFACT_ROOT = os.getenv("MLFLOW_ARTIFACT_ROOT", (ROOT / "mlruns").as_uri())
EXPERIMENT_NAME = "credit-risk-xai"
MODEL_NAME = "credit-risk"
CHAMPION_ALIAS = "champion"
MODEL_URI = os.getenv("MODEL_URI", f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}")
# Champion figé et versionné dans le dépôt (scripts/export_model.py) : modèle + explainer, registry_info.json,
# références du train. Utilisé par le monitoring, les tests, la validation et la démo : identique sur toutes les
# plateformes, contrairement à un réentraînement (XGBoost Windows ≠ Linux, voir CLAUDE.md).
CHAMPION_DIR = ROOT / "models" / "champion"

SEED = 42

# Matrice de coût du German Credit : accorder un crédit à un mauvais payeur (FN) coûte 5 × plus
# que refuser un bon payeur (FP). Seuil de Bayes pour des probabilités calibrées : FP / (FP + FN).
COST_FN = 5.0
COST_FP = 1.0
THEORETICAL_THRESHOLD = COST_FP / (COST_FP + COST_FN)  # ≈ 0,167
# Confirmation sur les prédictions hors pli (OOF) de la CV (800 lignes) : on garde le seuil théorique si son
# coût OOF est à moins de THRESHOLD_TOLERANCE (5 %) de l'optimum OOF, sinon on prend l'optimum OOF.
THRESHOLD_TOLERANCE = 0.05
THRESHOLD_GRID = (0.01, 0.99, 0.01)

# Validation croisée stratifiée (sur train + validation, le test reste réservé) : métriques de référence
CV_FOLDS = 5

# Promotion « explainability-aware » :
# - bloquée si l'additivité SHAP échoue ;
# - AUC CV moyenne du candidat ≥ celle du champion − marge de non-infériorité (une petite perte est
#   acceptable, p. ex. pour retirer des attributs sensibles ; l'écart-type CV est de l'ordre de 0,03) ;
# - Spearman entre importances SHAP candidat/champion logué ; sous SPEARMAN_WARN : alerte non bloquante.
AUC_NON_INFERIORITY_MARGIN = 0.01
SPEARMAN_WARN = 0.8

TOP_K = 3
ADDITIVITY_TOL = 1e-4  # tolérance |base + Σ SHAP − marge| en log-odds

XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1.0,
    "reg_lambda": 1.0,
    "eval_metric": "logloss",
    # pas de scale_pos_weight : il fausserait les probabilités renvoyées par l'API
}

# Types XGBoost à déclarer pour la sérialisation skops de MLflow 3.18 (mlflow.sklearn.log_model)
SKOPS_TRUSTED_TYPES = ["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"]
