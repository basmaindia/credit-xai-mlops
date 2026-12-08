"""Test d'installation : mlflow.shap.log_explainer avec un TreeExplainer XGBoost, backend SQLite."""

import sys
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import shap
import xgboost as xgb
from mlflow import MlflowClient
from sklearn.datasets import make_classification

print(
    "python",
    sys.version.split()[0],
    "| mlflow",
    mlflow.__version__,
    "| shap",
    shap.__version__,
    "| xgboost",
    xgb.__version__,
    "| numpy",
    np.__version__,
)

work = Path(tempfile.mkdtemp(prefix="mlflow_smoke_"))
mlflow.set_tracking_uri(f"sqlite:///{(work / 'mlflow.db').as_posix()}")
mlflow.set_experiment("smoke")
print("hasattr mlflow.shap.log_explainer:", hasattr(mlflow.shap, "log_explainer"))

X, y = make_classification(n_samples=300, n_features=6, random_state=0)
model = xgb.XGBClassifier(n_estimators=30, max_depth=3).fit(X, y)
explainer = shap.TreeExplainer(model)
sv = explainer(X[:20])
margin = model.predict(X[:20], output_margin=True)
err = np.abs(sv.base_values + sv.values.sum(axis=1) - margin).max()
print("additivity max error:", err)

with mlflow.start_run() as run:
    mlflow.sklearn.log_model(
        model,
        name="model",
        registered_model_name="smoke-model",
        skops_trusted_types=["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"],
    )
    for kw in ({}, {"serialize_model_using_mlflow": False}):
        try:
            mlflow.shap.log_explainer(explainer, name="explainer", **kw)
            print("log_explainer OK with", kw or "defaults")
            break
        except Exception as e:  # noqa: BLE001
            print("log_explainer FAILED with", kw or "defaults", "->", type(e).__name__, str(e)[:300])
    run_id = run.info.run_id

client = MlflowClient()
client.set_registered_model_alias("smoke-model", "champion", "1")
mv = client.get_model_version_by_alias("smoke-model", "champion")
client.set_model_version_tag("smoke-model", mv.version, "explainer_run_id", run_id)
print("alias champion -> version", mv.version, "run", mv.run_id == run_id)

loaded_model = mlflow.sklearn.load_model("models:/smoke-model@champion")
loaded_expl = mlflow.shap.load_explainer(f"runs:/{run_id}/explainer")
sv2 = loaded_expl(X[:20])
print(
    "reloaded explainer type:",
    type(loaded_expl).__name__,
    "| same shap values:",
    np.allclose(sv.values, sv2.values),
    "| same predictions:",
    np.allclose(model.predict_proba(X), loaded_model.predict_proba(X)),
)
