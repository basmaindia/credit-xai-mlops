import io

import cloudpickle
import numpy as np
import shap
import xgboost as xgb
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=200, n_features=5, random_state=0)
m = xgb.XGBClassifier(n_estimators=10, max_depth=3).fit(X, y)
e = shap.TreeExplainer(m)
ref = e(X[:5]).values
# 1) serialisation native shap
try:
    b = io.BytesIO()
    e.save(b)
    b.seek(0)
    e2 = shap.Explainer.load(b)
    print("shap save/load native:", np.allclose(ref, e2(X[:5]).values))
except Exception as ex:
    print("shap save/load native FAILED:", type(ex).__name__, str(ex)[:150])
try:
    b = io.BytesIO()
    e.save(b, model_saver=False)
    b.seek(0)
    e2 = shap.TreeExplainer.load(b, model_loader=lambda f: m)
    print("shap save/load TreeExplainer, modele externe:", np.allclose(ref, e2(X[:5]).values))
except Exception as ex:
    print("shap TreeExplainer.load FAILED:", type(ex).__name__, str(ex)[:150])
# 2) cloudpickle
e3 = cloudpickle.loads(cloudpickle.dumps(e))
print("cloudpickle roundtrip:", np.allclose(ref, e3(X[:5]).values))
