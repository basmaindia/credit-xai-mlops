"""Dérive des entrées et des explications : PSI par variable, stabilité du classement SHAP, statuts.

PSI = Σ (p_cur − p_ref) · ln(p_cur / p_ref) sur des classes définies par la référence :
- numériques / SHAP : déciles de la référence (bornes en double fusionnées, bords ouverts −∞ / +∞) ;
- catégorielles : modalités (union référence ∪ courant).
Seuils usuels : < 0,1 stable · 0,1–0,25 modéré · > 0,25 dérive significative.

PSI des explications « matériel » : le PSI ignore l'échelle. Une variable peu importante a des SHAP minuscules
(≈ 0,03 log-odds) mais qui dépendent de sa valeur : si ses entrées dérivent, ses SHAP changent de décile et le
PSI brut explose alors que l'explication ne change pas de façon significative. Pour les SHAP, les déciles de
référence plus proches que SHAP_MIN_WIDTH (0,1 log-odds ≈ 2 points de probabilité autour de 30 %) sont
fusionnés : seuls les changements de contribution significatifs comptent. Le PSI SHAP brut est aussi calculé.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PSI_BINS = 10
PSI_EPS = 1e-6
PSI_STABLE = 0.10
PSI_DRIFT = 0.25
SHAP_MIN_WIDTH = 0.10  # log-odds
SPEARMAN_ALERT = 0.80  # stabilité du classement global des importances SHAP
STATUS_ORDER = {"stable": 0, "modéré": 1, "dérive": 2}


def _psi(p_ref: np.ndarray, p_cur: np.ndarray, eps: float = PSI_EPS) -> float:
    p_ref = np.clip(p_ref, eps, None)
    p_cur = np.clip(p_cur, eps, None)
    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))


def quantile_edges(ref: np.ndarray, bins: int = PSI_BINS, min_width: float = 0.0) -> np.ndarray:
    """Bornes internes = quantiles de la référence, dédoublonnées (variables discrètes → moins de classes).

    Avec `min_width` > 0, les bornes sont regroupées tant que leur écart est < min_width :
    - groupe d'étendue < min_width (amas dense de valeurs quasi identiques) → supprimé : l'amas forme une
      seule classe, un déplacement à l'intérieur ne compte pas ;
    - groupe plus étendu → sous-échantillonné (bornes conservées espacées d'au moins min_width) ;
    - borne isolée → conservée.
    """
    qs = np.unique(np.quantile(np.asarray(ref, dtype=float), np.linspace(0, 1, bins + 1)[1:-1]))
    if min_width <= 0 or len(qs) < 2:
        return qs
    groups: list[list[float]] = [[float(qs[0])]]
    for q in qs[1:]:
        if q - groups[-1][-1] < min_width:
            groups[-1].append(float(q))
        else:
            groups.append([float(q)])
    kept: list[float] = []
    for g in groups:
        if len(g) > 1 and g[-1] - g[0] < min_width:
            continue
        for q in g:
            if not kept or q - kept[-1] >= min_width:
                kept.append(q)
    return np.array(kept)


def psi_numeric(ref, cur, bins: int = PSI_BINS, min_width: float = 0.0) -> float:
    edges = quantile_edges(ref, bins, min_width)
    ref_idx = np.searchsorted(edges, np.asarray(ref, dtype=float), side="right")
    cur_idx = np.searchsorted(edges, np.asarray(cur, dtype=float), side="right")
    k = len(edges) + 1
    p_ref = np.bincount(ref_idx, minlength=k) / len(ref_idx)
    p_cur = np.bincount(cur_idx, minlength=k) / len(cur_idx)
    return _psi(p_ref, p_cur)


def psi_categorical(ref, cur) -> float:
    ref, cur = pd.Series(ref).astype(str), pd.Series(cur).astype(str)
    cats = sorted(set(ref) | set(cur))
    p_ref = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    p_cur = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return _psi(p_ref, p_cur)


def psi_frame(
    ref: pd.DataFrame, cur: pd.DataFrame, categorical: list[str] | None = None, min_width: float = 0.0
) -> pd.Series:
    """PSI par colonne commune (catégorielle si listée, numérique sinon)."""
    categorical = set(categorical or [])
    out = {
        col: psi_categorical(ref[col], cur[col]) if col in categorical
        else psi_numeric(ref[col], cur[col], min_width=min_width)
        for col in ref.columns
        if col in cur.columns
    }
    return pd.Series(out, name="psi")


def psi_status(psi: float) -> str:
    return "stable" if psi < PSI_STABLE else ("modéré" if psi <= PSI_DRIFT else "dérive")


def worst(*statuses: str) -> str:
    return max(statuses, key=STATUS_ORDER.__getitem__)


def ranking_spearman(ref_shap: pd.DataFrame, cur_shap: pd.DataFrame) -> float:
    """Spearman entre importances globales (mean|SHAP|) de la référence et du lot courant."""
    a = ref_shap.abs().mean()
    b = cur_shap[a.index].abs().mean()
    return float(spearmanr(a.to_numpy(), b.to_numpy()).statistic)


def drift_summary(
    ref_inputs: pd.DataFrame,
    cur_inputs: pd.DataFrame,
    ref_shap: pd.DataFrame,
    cur_shap: pd.DataFrame,
    categorical: list[str],
) -> dict:
    """PSI entrées + PSI SHAP par variable, Spearman, statuts (entrées, explications, global)."""
    psi_in = psi_frame(ref_inputs, cur_inputs, categorical)
    psi_sh = psi_frame(ref_shap, cur_shap, min_width=SHAP_MIN_WIDTH)  # SHAP : numériques, PSI « matériel »
    psi_sh_raw = psi_frame(ref_shap, cur_shap)
    rho = ranking_spearman(ref_shap, cur_shap)
    input_status = psi_status(psi_in.max())
    shap_status = psi_status(psi_sh.max())
    if rho < SPEARMAN_ALERT:
        shap_status = worst(shap_status, "modéré")
    table = pd.DataFrame({"psi_input": psi_in, "psi_shap": psi_sh, "psi_shap_raw": psi_sh_raw})
    table["mean_abs_shap_ref"] = ref_shap.abs().mean()
    table["mean_abs_shap_cur"] = cur_shap[ref_shap.columns].abs().mean()
    table["status_input"] = table["psi_input"].map(psi_status)
    table["status_shap"] = table["psi_shap"].map(psi_status)
    return {
        "n": len(cur_inputs),
        "table": table.sort_values("mean_abs_shap_ref", ascending=False),
        "max_psi_input": float(psi_in.max()),
        "max_psi_input_feature": str(psi_in.idxmax()),
        "max_psi_shap": float(psi_sh.max()),
        "max_psi_shap_feature": str(psi_sh.idxmax()),
        "max_psi_shap_raw": float(psi_sh_raw.max()),
        "spearman_importance": rho,
        "status_input": input_status,
        "status_shap": shap_status,
        "status": worst(input_status, shap_status),
    }
