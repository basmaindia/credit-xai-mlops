"""Validation croisée et règle de promotion « explainability-aware » du registre."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from credit_xai import config
from credit_xai.features import build_pipeline


# --------------------------------------------------------------------------- validation croisée
def cross_validate(
    X: pd.DataFrame,
    y: pd.Series,
    categorical: list[str],
    numeric: list[str],
    folds: int = config.CV_FOLDS,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """AUC et Brier par pli (StratifiedKFold mélangé, graine fixe → mêmes plis pour toutes les variantes)."""
    rows = []
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (tr, va) in enumerate(skf.split(X, y)):
        pipe = build_pipeline(categorical=categorical, numeric=numeric, seed=seed)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        p = pipe.predict_proba(X.iloc[va])[:, 1]
        rows.append({"fold": fold, "auc": roc_auc_score(y.iloc[va], p), "brier": brier_score_loss(y.iloc[va], p)})
    return pd.DataFrame(rows)


def summarize_cv(cv: pd.DataFrame, suffix: str = "") -> dict[str, float]:
    """Moyenne et écart-type (ddof=1) → cv_auc_mean, cv_auc_std, cv_brier_mean, cv_brier_std (+ suffixe)."""
    return {
        f"cv_{m}_{stat}{suffix}": float(getattr(cv[m], stat)())
        for m in ("auc", "brier")
        for stat in ("mean", "std")
    }


# --------------------------------------------------------------------------- promotion
def importance_spearman(candidate: pd.Series, champion: pd.Series) -> float | None:
    """Spearman entre importances globales (mean|SHAP|) sur les variables communes ; None si < 3 communes."""
    common = sorted(set(candidate.index) & set(champion.index))
    if len(common) < 3:
        return None
    rho = spearmanr(candidate[common].to_numpy(), champion[common].to_numpy()).statistic
    return float(rho)


@dataclass
class Candidate:
    metrics: dict[str, float]
    importance: pd.Series
    additivity_ok: bool = True


@dataclass
class Decision:
    promote: bool
    reasons: list[str] = field(default_factory=list)
    spearman: float | None = None
    auc_metric: str | None = None


def decide_promotion(
    candidate: Candidate,
    champion: Candidate | None,
    margin: float = config.AUC_NON_INFERIORITY_MARGIN,
    spearman_warn: float = config.SPEARMAN_WARN,
) -> Decision:
    d = Decision(promote=False)
    if champion is not None:
        d.spearman = importance_spearman(candidate.importance, champion.importance)
        if d.spearman is not None and d.spearman < spearman_warn:
            d.reasons.append(f"alerte : classement SHAP différent du champion (Spearman {d.spearman:.2f})")

    if not candidate.additivity_ok:
        d.reasons.insert(0, "bloquée : additivité SHAP violée")
        return d
    if champion is None:
        d.promote = True
        d.reasons.insert(0, "promue : aucun champion")
        return d

    # métrique de référence : AUC CV moyenne ; repli sur l'AUC test si le champion n'a pas de CV
    d.auc_metric = "cv_auc_mean" if "cv_auc_mean" in champion.metrics and "cv_auc_mean" in candidate.metrics \
        else "test_auc"
    new, old = candidate.metrics[d.auc_metric], champion.metrics.get(d.auc_metric, -np.inf)
    if new < old - margin:
        d.reasons.insert(0, f"refusée : {d.auc_metric} {new:.4f} < champion {old:.4f} − {margin}")
        return d
    d.promote = True
    d.reasons.insert(0, f"promue : {d.auc_metric} {new:.4f} vs champion {old:.4f} (marge {margin})")
    return d
