"""Point d'entrée « models-from-code » MLflow du modèle pyfunc credit-risk (pas de pickle de la classe)."""
import mlflow

from credit_xai.pyfunc_model import CreditRiskModel

mlflow.models.set_model(CreditRiskModel())
