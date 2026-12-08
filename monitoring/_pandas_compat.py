"""Compatibilité Evidently 0.7.23 ↔ pandas 3.x (à importer AVANT `import evidently`).

Evidently 0.7.23 (dernière version au 08/12/2026) importe `pandas.core.dtypes.common.infer_dtype_from_object`,
fonction interne supprimée en pandas 3.0 → ImportError à l'import. Elle n'est utilisée que par les anciens tests
d'intégrité (`evidently.legacy.tests`), pas par DataDriftPreset. On réinstalle une version équivalente à celle de
pandas 2.x uniquement si elle manque ; à retirer dès qu'Evidently supporte pandas 3.
Alternative écartée : rétrograder pandas en 2.3 pour tout le projet (MLflow, sklearn, API déjà validés en 3.1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.core.dtypes.common as _common


def _infer_dtype_from_object(dtype) -> type:
    """Type numpy/scalaire associé à un dtype (équivalent de la fonction pandas 2.x pour les cas usuels)."""
    if isinstance(dtype, type) and issubclass(dtype, np.generic):
        return dtype
    if isinstance(dtype, str) and dtype in {"datetimetz", "datetime64tz"}:
        return pd.DatetimeTZDtype.type
    return pd.api.types.pandas_dtype(dtype).type


if not hasattr(_common, "infer_dtype_from_object"):
    _common.infer_dtype_from_object = _infer_dtype_from_object
    PATCHED = True
else:
    PATCHED = False
