"""Prédiction explicable du risque de défaut de crédit : code partagé (train, API, monitoring, tests)."""
import os

# Avant tout import de mlflow : coupe l'astuce « agent hint » affichée par MLflow 3.18 à l'import.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
