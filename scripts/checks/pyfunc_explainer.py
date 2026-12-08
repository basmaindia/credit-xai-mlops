import pathlib
import tempfile

import cloudpickle
import mlflow
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from mlflow import MlflowClient
from sklearn.datasets import make_classification


class ShapExplainerModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        with open(context.artifacts["explainer"], "rb") as f:
            self.explainer = cloudpickle.load(f)

    def predict(self, context, model_input):
        return pd.DataFrame(self.explainer.shap_values(model_input), columns=model_input.columns)


work = pathlib.Path(tempfile.mkdtemp())
mlflow.set_tracking_uri(f"sqlite:///{(work / 'm.db').as_posix()}")
X, y = make_classification(n_samples=200, n_features=5, random_state=0)
X = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
m = xgb.XGBClassifier(n_estimators=10, max_depth=3).fit(X, y)
e = shap.TreeExplainer(m)
p = work / "explainer.pkl"
p.write_bytes(cloudpickle.dumps(e))
with mlflow.start_run() as r:
    mlflow.sklearn.log_model(
        m,
        name="model",
        registered_model_name="credit-risk",
        skops_trusted_types=["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"],
    )
    mlflow.pyfunc.log_model(
        name="explainer",
        python_model=ShapExplainerModel(),
        artifacts={"explainer": str(p)},
        input_example=X.head(2),
        registered_model_name="credit-risk-explainer",
    )
c = MlflowClient()
c.set_registered_model_alias("credit-risk", "champion", "1")
c.set_registered_model_alias("credit-risk-explainer", "champion", "1")
mv = c.get_model_version_by_alias("credit-risk", "champion")
ev = c.get_model_version_by_alias("credit-risk-explainer", "champion")
print("meme run :", mv.run_id == ev.run_id == r.info.run_id)
pe = mlflow.pyfunc.load_model("models:/credit-risk-explainer@champion")
pm = mlflow.sklearn.load_model("models:/credit-risk@champion")
print("SHAP identiques apres rechargement :", np.allclose(pe.predict(X.head(20)).values, e.shap_values(X.head(20))))
print("modele identique :", np.allclose(pm.predict_proba(X), m.predict_proba(X)))
# acces a l'objet TreeExplainer brut (expected_value, base + somme = marge)
raw = pe.unwrap_python_model().explainer
sv = raw(X.head(20))
err = np.abs(sv.base_values + sv.values.sum(1) - pm.predict(X.head(20), output_margin=True)).max()
print("additivite apres rechargement, erreur max :", err)
