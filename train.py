"""Entraînement XGBoost + SHAP + enregistrement MLflow (modèle pyfunc unique + explications).

Usage : python train.py
Sortie : un run MLflow (paramètres, métriques, artefacts SHAP/calibration/monitoring), une nouvelle version
du modèle « credit-risk » au registre, promue à l'alias « champion » si elle est au moins aussi bonne.
"""
from __future__ import annotations

import json
import logging
import tempfile
import warnings
from pathlib import Path

import cloudpickle
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import sklearn  # noqa: E402
import xgboost  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from credit_xai import config  # noqa: E402
from credit_xai.data import (  # noqa: E402
    ALL_CATEGORICAL,
    CATEGORICAL,
    FEATURES,
    NUMERIC,
    SENSITIVE,
    load_credit,
    split,
)
from credit_xai.explain import (  # noqa: E402
    additivity_error,
    global_importance,
    make_explainer,
    model_margin,
    plot_summary,
    plot_waterfall,
    shap_values,
    top_k,
)
from credit_xai.features import build_pipeline  # noqa: E402
from credit_xai.governance import Candidate, cross_validate, decide_promotion, summarize_cv  # noqa: E402

log = logging.getLogger("train")


# --------------------------------------------------------------------------- seuil et métriques
def expected_cost(y: np.ndarray, proba: np.ndarray, threshold: float) -> float:
    pred = (proba >= threshold).astype(int)
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return config.COST_FN * fn + config.COST_FP * fp


def choose_threshold(y_val: np.ndarray, p_val: np.ndarray) -> dict:
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    costs = np.array([expected_cost(y_val, p_val, t) for t in grid])
    best = float(grid[int(np.argmin(costs))])  # argmin → plus petit seuil en cas d'égalité
    theo = config.THEORETICAL_THRESHOLD
    chosen = best if config.THRESHOLD_STRATEGY == "validation" else theo
    return {
        "grid": grid,
        "costs": costs,
        "val_optimal_threshold": best,
        "theoretical_threshold": theo,
        "threshold": chosen,
        "val_cost_at_theoretical": expected_cost(y_val, p_val, theo),
        "val_cost_at_optimal": float(costs.min()),
        "val_cost_at_0_5": expected_cost(y_val, p_val, 0.5),
    }


def expected_calibration_error(y: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    bins = np.quantile(proba, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(bins, proba, side="right") - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(proba[mask].mean() - y[mask].mean())
    return float(ece)


def classification_metrics(prefix: str, y: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    cost = config.COST_FN * fn + config.COST_FP * fp
    return {
        f"{prefix}_auc": roc_auc_score(y, proba),
        f"{prefix}_logloss": log_loss(y, proba),
        f"{prefix}_brier": brier_score_loss(y, proba),
        f"{prefix}_brier_baseline": brier_score_loss(y, np.full_like(proba, y.mean(), dtype=float)),
        f"{prefix}_ece": expected_calibration_error(y, proba),
        f"{prefix}_accuracy": accuracy_score(y, pred),
        f"{prefix}_recall_bad": recall_score(y, pred, zero_division=0),
        f"{prefix}_precision_bad": precision_score(y, pred, zero_division=0),
        f"{prefix}_cost": float(cost),
        f"{prefix}_cost_per_applicant": float(cost) / len(y),
        f"{prefix}_cost_at_0_5": expected_cost(y, proba, 0.5),
        f"{prefix}_tn": int(tn),
        f"{prefix}_fp": int(fp),
        f"{prefix}_fn": int(fn),
        f"{prefix}_tp": int(tp),
    }


# --------------------------------------------------------------------------- graphiques
def plot_reliability(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", label="calibration parfaite")
    for name, (y, p) in curves.items():
        frac_pos, mean_pred = calibration_curve(y, p, n_bins=8, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=name)
    ax.set_xlabel("Probabilité de défaut prédite")
    ax.set_ylabel("Fréquence observée de défaut")
    ax.set_title("Courbe de fiabilité")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_cost_curve(th: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(th["grid"], th["costs"])
    ax.axvline(th["theoretical_threshold"], c="red", ls="--", label=f"théorique {th['theoretical_threshold']:.3f}")
    best = th["val_optimal_threshold"]
    ax.axvline(best, c="green", ls=":", label=f"optimum validation {best:.2f}")
    ax.set_xlabel("Seuil de décision")
    ax.set_ylabel(f"Coût validation ({config.COST_FN:g}×FN + {config.COST_FP:g}×FP)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- MLflow
def setup_mlflow(tracking_uri: str, artifact_root: str) -> str:
    mlflow.set_tracking_uri(tracking_uri)
    exp = mlflow.get_experiment_by_name(config.EXPERIMENT_NAME)
    if exp is None:
        exp_id = mlflow.create_experiment(config.EXPERIMENT_NAME, artifact_location=artifact_root)
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


def load_champion(client: MlflowClient) -> tuple[object | None, Candidate | None]:
    """Version champion actuelle et ses métriques + importance SHAP (artefact shap/shap_importance.csv)."""
    try:
        mv = client.get_model_version_by_alias(config.MODEL_NAME, config.CHAMPION_ALIAS)
    except MlflowException:
        return None, None
    metrics = client.get_run(mv.run_id).data.metrics
    path = mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="shap/shap_importance.csv")
    importance = pd.read_csv(path, index_col="feature")["mean_abs_shap"]
    return mv, Candidate(metrics=dict(metrics), importance=importance)


def main(tracking_uri: str | None = None, artifact_root: str | None = None) -> dict:
    tracking_uri = tracking_uri or config.TRACKING_URI
    artifact_root = artifact_root or config.ARTIFACT_ROOT
    setup_mlflow(tracking_uri, artifact_root)
    client = MlflowClient()

    X_all, y = load_credit()
    s = split(X_all[FEATURES], y)  # le modèle ne voit jamais les attributs sensibles

    # --- validation croisée 5 plis sur train + validation (test réservé), avec / sans attributs sensibles
    dev_idx = s.X_train.index.append(s.X_val.index)
    cv = cross_validate(X_all.loc[dev_idx], y.loc[dev_idx], CATEGORICAL, NUMERIC)
    cv_sens = cross_validate(X_all.loc[dev_idx], y.loc[dev_idx], ALL_CATEGORICAL, NUMERIC)
    cv_metrics = {**summarize_cv(cv), **summarize_cv(cv_sens, "_with_sensitive")}
    cv_metrics["cv_auc_delta_without_sensitive"] = cv_metrics["cv_auc_mean"] - cv_metrics["cv_auc_mean_with_sensitive"]
    cv_metrics["cv_brier_delta_without_sensitive"] = (
        cv_metrics["cv_brier_mean"] - cv_metrics["cv_brier_mean_with_sensitive"]
    )

    pipeline = build_pipeline()
    pipeline.fit(s.X_train, s.y_train)

    p_val = pipeline.predict_proba(s.X_val)[:, 1]
    p_test = pipeline.predict_proba(s.X_test)[:, 1]
    th = choose_threshold(s.y_val.to_numpy(), p_val)
    threshold = th["threshold"]

    # --- SHAP
    explainer = make_explainer(pipeline)
    shap_train, base = shap_values(pipeline, explainer, s.X_train)
    shap_test, _ = shap_values(pipeline, explainer, s.X_test)
    add_err = max(
        additivity_error(shap_train, base, model_margin(pipeline, s.X_train)),
        additivity_error(shap_test, base, model_margin(pipeline, s.X_test)),
    )
    additivity_ok = add_err <= config.ADDITIVITY_TOL  # sinon : enregistré mais promotion bloquée
    importance = global_importance(shap_test)

    champion_mv, champion = load_champion(client)

    metrics = {
        **cv_metrics,
        **classification_metrics("test", s.y_test.to_numpy(), p_test, threshold),
        **{k: v for k, v in classification_metrics("val", s.y_val.to_numpy(), p_val, threshold).items()
           if k.split("_", 1)[1] in {"auc", "logloss", "brier", "brier_baseline", "ece"}},
        "val_optimal_threshold": th["val_optimal_threshold"],
        "val_cost_at_theoretical": th["val_cost_at_theoretical"],
        "val_cost_at_optimal": th["val_cost_at_optimal"],
        "val_cost_at_0_5": th["val_cost_at_0_5"],
        "shap_base_value": base,
        "shap_additivity_max_error": add_err,
        "shap_additivity_ok": float(additivity_ok),
        **{f"shap_mean_abs_{f}": float(v) for f, v in importance.items()},
    }

    params = {
        **{f"xgb_{k}": v for k, v in config.XGB_PARAMS.items()},
        "seed": config.SEED,
        "encoding": "ordinal (une colonne par variable d'origine)",
        "n_features": len(FEATURES),
        "n_categorical": len(CATEGORICAL),
        "n_numeric": len(NUMERIC),
        "n_train": len(s.X_train),
        "n_val": len(s.X_val),
        "n_test": len(s.X_test),
        "cost_fn": config.COST_FN,
        "cost_fp": config.COST_FP,
        "threshold_strategy": config.THRESHOLD_STRATEGY,
        "theoretical_threshold": round(th["theoretical_threshold"], 6),
        "threshold": round(threshold, 6),
        "scale_pos_weight": "non utilisé (probabilités non faussées)",
        "shap_explainer": "TreeExplainer tree_path_dependent, sortie log-odds",
        "reference_set": "train",
        "excluded_sensitive_features": ",".join(SENSITIVE),
        "cv_folds": config.CV_FOLDS,
        "cv_scope": "train + validation (800), test réservé",
        "promotion_metric": "cv_auc_mean",
        "auc_non_inferiority_margin": config.AUC_NON_INFERIORITY_MARGIN,
    }

    with mlflow.start_run(run_name="xgb-shap") as run, tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        run_id = run.info.run_id
        mlflow.set_tags(
            {
                "dataset": "OpenML credit-g v1 (German Credit)",
                "positive_class": "bad (défaut)",
                "shap_version": shap.__version__,
                "xgboost_version": xgboost.__version__,
                "sklearn_version": sklearn.__version__,
            }
        )
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_input(
            mlflow.data.from_pandas(s.X_train.assign(default=s.y_train), name="credit-g-train", targets="default"),
            context="training",
        )

        # --- évaluation : calibration et coût
        eval_dir = tmp / "evaluation"
        eval_dir.mkdir()
        curves = {"validation": (s.y_val, p_val), "test": (s.y_test, p_test)}
        plot_reliability(curves, eval_dir / "reliability_curve.png")
        plot_cost_curve(th, eval_dir / "cost_vs_threshold.png")
        pd.concat([cv.assign(variant="sans_sensibles"), cv_sens.assign(variant="avec_sensibles")]).to_csv(
            eval_dir / "cv_folds.csv", index=False
        )
        mlflow.log_artifacts(str(eval_dir), "evaluation")
        mlflow.log_dict(
            {
                "excluded_features": SENSITIVE,
                "rationale": "attributs sensibles (sexe/situation familiale, travailleur étranger) exclus du modèle",
                "cv_folds": config.CV_FOLDS,
                "without_sensitive": summarize_cv(cv),
                "with_sensitive": summarize_cv(cv_sens),
                "auc_delta_without_minus_with": cv_metrics["cv_auc_delta_without_sensitive"],
                "brier_delta_without_minus_with": cv_metrics["cv_brier_delta_without_sensitive"],
            },
            "responsible_ai/sensitive_features_comparison.json",
        )

        # --- explications globales
        shap_dir = tmp / "shap"
        shap_dir.mkdir()
        X_test_enc = pipeline.named_steps["prep"].transform(s.X_test)
        plot_summary(shap_test, X_test_enc, str(shap_dir / "shap_summary.png"), kind="dot")
        plot_summary(shap_test, X_test_enc, str(shap_dir / "shap_importance_bar.png"), kind="bar")
        importance.to_frame().rename_axis("feature").to_csv(shap_dir / "shap_importance.csv")

        # --- explications locales d'exemple (risque max et min du test)
        examples = {}
        for label, idx in (("risque_max", p_test.argmax()), ("risque_min", p_test.argmin())):
            row_id = s.X_test.index[idx]
            examples[label] = {
                "input": {k: (v if isinstance(v, str) else float(v)) for k, v in s.X_test.loc[row_id].items()},
                "probability": float(p_test[idx]),
                "decision": "refus" if p_test[idx] >= threshold else "accord",
                "base_value": base,
                "top3": top_k(shap_test.loc[row_id], s.X_test.loc[row_id]),
            }
            plot_waterfall(shap_test.loc[row_id], base, s.X_test.loc[row_id], str(shap_dir / f"waterfall_{label}.png"))
        (shap_dir / "local_explanation_examples.json").write_text(
            json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        mlflow.log_artifacts(str(shap_dir), "shap")

        # --- références pour le monitoring (distribution SHAP + entrées)
        mon_dir = tmp / "monitoring"
        mon_dir.mkdir()
        shap_train.to_parquet(mon_dir / "shap_reference.parquet")
        s.X_train.to_parquet(mon_dir / "inputs_reference.parquet")
        (mon_dir / "reference_meta.json").write_text(
            json.dumps(
                {"source": "train", "n": len(s.X_train), "base_value": base,
                 "mean_abs_shap": importance.round(6).to_dict(), "features": FEATURES},
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )
        mlflow.log_artifacts(str(mon_dir), "monitoring")

        # --- visibilité : pipeline sklearn et mlflow.shap (non chargés par l'API)
        mlflow.sklearn.log_model(pipeline, name="pipeline_sklearn", skops_trusted_types=config.SKOPS_TRUSTED_TYPES)
        try:
            mlflow.shap.log_explainer(explainer, name="shap_explainer")
            mlflow.set_tag("mlflow_shap_explainer", "logué ; load_explainer cassé en shap 0.50/0.51 (voir CLAUDE.md)")
        except Exception as exc:  # noqa: BLE001 — visibilité seulement, ne doit pas bloquer l'entraînement
            mlflow.set_tag("mlflow_shap_explainer", f"échec : {type(exc).__name__}")

        # --- source de vérité : pyfunc unique pipeline + explainer
        art_dir = tmp / "pyfunc"
        art_dir.mkdir()
        (art_dir / "pipeline.pkl").write_bytes(cloudpickle.dumps(pipeline))
        (art_dir / "explainer.pkl").write_bytes(cloudpickle.dumps(explainer))
        (art_dir / "config.json").write_text(
            json.dumps({"threshold": threshold, "top_k": config.TOP_K, "features": FEATURES,
                        "categorical": CATEGORICAL, "numeric": NUMERIC, "base_value": base}, indent=2),
            encoding="utf-8",
        )
        info = mlflow.pyfunc.log_model(
            name="credit_risk",
            python_model=str(config.ROOT / "credit_xai" / "serving_model.py"),
            code_paths=[str(config.ROOT / "credit_xai")],
            artifacts={k: str(art_dir / f) for k, f in
                       (("pipeline", "pipeline.pkl"), ("explainer", "explainer.pkl"), ("config", "config.json"))},
            input_example=s.X_test.head(3),
            pip_requirements=str(config.ROOT / "requirements.txt"),
            registered_model_name=config.MODEL_NAME,
        )

        version = str(info.registered_model_version)
        for key, val in {
            "model_version": version,
            "run_id": run_id,
            "threshold": f"{threshold:.6f}",
            "threshold_strategy": config.THRESHOLD_STRATEGY,
            "explainer": "TreeExplainer embarqué (cloudpickle)",
            "shap_version": shap.__version__,
            "xgboost_version": xgboost.__version__,
            "test_auc": f"{metrics['test_auc']:.4f}",
            "cv_auc": f"{metrics['cv_auc_mean']:.4f} ± {metrics['cv_auc_std']:.4f}",
            "excluded_features": ",".join(SENSITIVE),
        }.items():
            client.set_model_version_tag(config.MODEL_NAME, version, key, val)
        client.update_model_version(
            config.MODEL_NAME, version,
            description=f"XGBoost + TreeExplainer embarqué. Seuil {threshold:.3f} ({config.THRESHOLD_STRATEGY}). "
                        f"AUC CV {metrics['cv_auc_mean']:.3f} ± {metrics['cv_auc_std']:.3f}, "
                        f"AUC test {metrics['test_auc']:.3f}, "
                        f"Brier {metrics['test_brier']:.3f}. Sans attributs sensibles ({', '.join(SENSITIVE)}).",
        )
        decision = decide_promotion(Candidate(metrics, importance, additivity_ok), champion)
        if decision.spearman is not None:
            mlflow.log_metric("shap_rank_spearman_vs_champion", decision.spearman)
        if decision.promote:
            client.set_registered_model_alias(config.MODEL_NAME, config.CHAMPION_ALIAS, version)
        promoted = decision.promote
        prev = f"v{champion_mv.version}" if champion_mv is not None else "aucun"
        reason = " ; ".join(decision.reasons) + f" (champion précédent : {prev})"
        client.set_model_version_tag(config.MODEL_NAME, version, "promotion", reason)
        mlflow.set_tags({"registered_version": version, "promoted_champion": str(promoted),
                         "promotion_decision": reason, "compared_to_champion": prev})

    log.info("run %s — version %s %s", run_id, version, reason)
    return {
        "run_id": run_id,
        "model_version": version,
        "promoted": promoted,
        "promotion_reason": reason,
        "decision": decision,
        "cv": cv,
        "cv_with_sensitive": cv_sens,
        "metrics": metrics,
        "params": params,
        "threshold": th,
        "importance": importance,
        "pipeline": pipeline,
        "explainer": explainer,
        "split": s,
        "tracking_uri": tracking_uri,
    }


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # console Windows en cp1252
    sys.stderr.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    warnings.filterwarnings("ignore", category=FutureWarning)
    res = main()
    m = res["metrics"]
    print(f"\nRun {res['run_id']} → {config.MODEL_NAME} v{res['model_version']} ({res['promotion_reason']})")
    print(f"AUC test {m['test_auc']:.3f} | Brier {m['test_brier']:.3f} (base {m['test_brier_baseline']:.3f}) "
          f"| ECE {m['test_ece']:.3f} | seuil {res['threshold']['threshold']:.3f} "
          f"| coût test {m['test_cost']:.0f} (à 0,5 : {m['test_cost_at_0_5']:.0f})")
    print(f"CV 5 plis : AUC {m['cv_auc_mean']:.3f} ± {m['cv_auc_std']:.3f} | Brier {m['cv_brier_mean']:.3f} "
          f"± {m['cv_brier_std']:.3f} | avec attributs sensibles : AUC {m['cv_auc_mean_with_sensitive']:.3f} "
          f"(Δ {m['cv_auc_delta_without_sensitive']:+.4f})")
    if res["decision"].spearman is not None:
        print(f"Spearman importance SHAP vs champion : {res['decision'].spearman:.3f}")
    print("Top-5 SHAP global :", ", ".join(f"{f} ({v:.3f})" for f, v in res["importance"].head(5).items()))
