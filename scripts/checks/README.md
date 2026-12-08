# Diagnostic de la persistance de l'explainer SHAP (déc. 2026)

Scripts exécutés pendant la mise en place, conservés comme preuve du diagnostic (voir CLAUDE.md).

| Script | Ce qu'il montre |
|---|---|
| `smoke_mlflow_shap.py` | MLflow 3.18 + SQLite : additivité OK, registre/alias OK ; `mlflow.sklearn.log_model` d'un XGBoost exige `skops_trusted_types` ; `mlflow.shap.log_explainer` réussit mais `load_explainer` échoue. |
| `shap_roundtrip.py` | Le bug est dans SHAP (0.50/0.51) : `save`/`load` natif d'un TreeExplainer échoue (`Unsupported encoder type found: None`) ; cloudpickle fonctionne. shap ≤ 0.49 ne crée même pas de TreeExplainer sur XGBoost 3.x. |
| `pyfunc_explainer.py` | Solution retenue : explainer cloudpickle dans un modèle pyfunc enregistré ; rechargé depuis le registre, SHAP identiques et additivité conservée. |

Exécution : `.venv\Scripts\python.exe scripts\checks\<script>.py` (chaque script utilise une base SQLite temporaire).
