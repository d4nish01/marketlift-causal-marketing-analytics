"""Conventional campaign-response models: the predictive targeting baseline.

Four families are trained. Each family is tuned on cross-validated PR-AUC (the
right objective when the positive class is ~1%), selected on the validation
split and evaluated once on the held-out test split. The best family is
isotonic-calibrated and becomes the propensity baseline that causal models must
beat.

The stage is checkpointed per model because a single-core machine cannot tune
four families inside one process budget; ``finalize`` combines the checkpoints.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from marketlift.config import Settings
from marketlift.data.ingest import load_processed
from marketlift.evaluation import metrics
from marketlift.models.common import feature_frame, feature_names, make_pipeline, split_frames
from marketlift.reporting import style

optuna.logging.set_verbosity(optuna.logging.WARNING)

FAMILIES = ["logistic_regression", "random_forest", "lightgbm", "xgboost"]


@dataclass
class TrainedModel:
    name: str
    pipeline: object
    params: Dict
    cv_pr_auc: float
    val_metrics: Dict[str, float] = field(default_factory=dict)
    test_metrics: Dict[str, float] = field(default_factory=dict)


def _suggest(trial, name: str) -> Dict:
    if name == "logistic_regression":
        return {
            "C": trial.suggest_float("C", 1e-3, 10.0, log=True),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            "solver": "lbfgs",
        }
    if name == "random_forest":
        return {
            "n_estimators": 300,
            "max_depth": trial.suggest_categorical("max_depth", [6, 10, 14, 20]),
            "min_samples_leaf": trial.suggest_categorical("min_samples_leaf", [30, 80, 200]),
            "max_features": "sqrt",
            "class_weight": None,
            "n_jobs": -1,
            "random_state": 42,
        }
    if name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 700, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 64, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 300, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "n_jobs": -1,
            "random_state": 42,
            "verbose": -1,
        }
    if name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 700, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 7),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "n_jobs": -1,
            "random_state": 42,
            "eval_metric": "logloss",
            "verbosity": 0,
        }
    raise ValueError(name)


def _estimator(name: str, params: Dict):
    return {
        "logistic_regression": LogisticRegression,
        "random_forest": RandomForestClassifier,
        "lightgbm": LGBMClassifier,
        "xgboost": XGBClassifier,
    }[name](max_iter=3000, **params) if name == "logistic_regression" else {
        "random_forest": RandomForestClassifier,
        "lightgbm": LGBMClassifier,
        "xgboost": XGBClassifier,
    }[name](**params)


def _run_dir(settings: Settings) -> Path:
    d = settings.paths.resolve("artifacts/model_runs")
    d.mkdir(parents=True, exist_ok=True)
    return d


def make_cv(settings: Settings) -> StratifiedKFold:
    """Cross-validation splitter for tuning, driven by config/config.yaml.

    ``modeling.n_splits`` used to be ignored: the tuner always used three folds
    while the config file advertised five. The fold count and seed now come from
    the settings object, so the file describes the run that produced the
    artefacts.
    """
    return StratifiedKFold(
        n_splits=settings.modeling.n_splits,
        shuffle=True,
        random_state=settings.modeling.seed,
    )


def tune_and_store(name: str, settings: Settings) -> Dict:
    """Tune one family, score validation/test, checkpoint predictions to disk."""
    df = load_processed(settings)
    parts = split_frames(df)
    Xtr, ytr = feature_frame(parts["train"]), parts["train"]["conversion"].to_numpy()
    Xva, yva = feature_frame(parts["val"]), parts["val"]["conversion"].to_numpy()
    Xte, yte = feature_frame(parts["test"]), parts["test"]["conversion"].to_numpy()

    cv = make_cv(settings)
    if name == "random_forest":
        # Random Forest is a reference model, not the expected winner. Tuning it
        # costs ~16s per fit on one core, so a fixed, standard configuration is
        # used and its validation score is reported without hyper-parameter search.
        params = {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 80,
                  "max_features": "sqrt", "class_weight": None, "n_jobs": -1,
                  "random_state": settings.modeling.seed}
        pipe = make_pipeline(RandomForestClassifier(**params))
        t0 = time.time()
        pipe.fit(Xtr, ytr)
        val_pred = pipe.predict_proba(Xva)[:, 1]
        test_pred = pipe.predict_proba(Xte)[:, 1]
        np.savez(_run_dir(settings) / f"{name}.npz", val_pred=val_pred, test_pred=test_pred)
        payload = {
            "name": name, "params": params, "cv_pr_auc": None, "n_trials": 0,
            "val": metrics.classification_metrics(yva, val_pred),
            "test": metrics.classification_metrics(yte, test_pred),
            "seconds": round(time.time() - t0, 1),
        }
        (_run_dir(settings) / f"{name}.json").write_text(json.dumps(payload, indent=2, default=float))
        print(f"[predictive] {name}: fixed config, val PR-AUC={payload['val']['pr_auc']:.4f} "
              f"({payload['seconds']}s)", flush=True)
        return payload

    def objective(trial):
        params = _suggest(trial, name)
        pipe = make_pipeline(_estimator(name, params), scale_numeric=(name == "logistic_regression"))
        scores = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="average_precision", n_jobs=1)
        return float(scores.mean())

    t0 = time.time()
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=settings.modeling.seed))
    study.optimize(objective, n_trials=trials, timeout=settings.modeling.optuna_timeout_seconds,
                   show_progress_bar=False)
    best_params = _suggest(optuna.trial.FixedTrial(study.best_params), name)
    pipe = make_pipeline(_estimator(name, best_params), scale_numeric=(name == "logistic_regression"))
    pipe.fit(Xtr, ytr)
    val_pred = pipe.predict_proba(Xva)[:, 1]
    test_pred = pipe.predict_proba(Xte)[:, 1]

    np.savez(_run_dir(settings) / f"{name}.npz", val_pred=val_pred, test_pred=test_pred)
    payload = {
        "name": name,
        "params": {k: (v if not isinstance(v, np.generic) else v.item()) for k, v in best_params.items()},
        "cv_pr_auc": float(study.best_value),
        "n_trials": len(study.trials),
        "val": metrics.classification_metrics(yva, val_pred),
        "test": metrics.classification_metrics(yte, test_pred),
        "seconds": round(time.time() - t0, 1),
    }
    (_run_dir(settings) / f"{name}.json").write_text(json.dumps(payload, indent=2, default=float))
    print(f"[predictive] {name}: cv PR-AUC={payload['cv_pr_auc']:.4f} "
          f"val={payload['val']['pr_auc']:.4f} test={payload['test']['pr_auc']:.4f} "
          f"({payload['seconds']}s)", flush=True)
    return payload


def _importance(model) -> pd.DataFrame:
    """Importance from a fitted pipeline or from the fitted estimator inside a
    CalibratedClassifierCV (which exposes ``estimator`` instead of ``named_steps``)."""
    if hasattr(model, "named_steps"):
        pipeline = model
    elif hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        pipeline = model.calibrated_classifiers_[0].estimator
    else:
        pipeline = model.estimator
    est = pipeline.named_steps["model"]
    names = feature_names(pipeline)
    if hasattr(est, "feature_importances_"):
        vals = est.feature_importances_
    elif hasattr(est, "coef_"):
        vals = np.abs(est.coef_).ravel()
    else:
        return pd.DataFrame(columns=["feature", "importance"])
    imp = pd.DataFrame({"feature": names[: len(vals)], "importance": vals})
    imp["importance"] = imp["importance"] / imp["importance"].sum()
    return imp.sort_values("importance", ascending=False).reset_index(drop=True)


def finalize(settings: Settings) -> Dict:
    """Select the best family on validation PR-AUC, calibrate, score and report."""
    style.set_style()
    run_dir = _run_dir(settings)
    checkpoints = {}
    for name in FAMILIES:
        path = run_dir / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"missing checkpoint for {name}; run that model first")
        checkpoints[name] = json.loads(path.read_text())

    best_name = max(checkpoints, key=lambda k: checkpoints[k]["val"]["pr_auc"])
    best = checkpoints[best_name]

    df = load_processed(settings)
    parts = split_frames(df)
    Xtr, ytr = feature_frame(parts["train"]), parts["train"]["conversion"].to_numpy()
    Xva, yva = feature_frame(parts["val"]), parts["val"]["conversion"].to_numpy()
    Xte, yte = feature_frame(parts["test"]), parts["test"]["conversion"].to_numpy()

    X_fit = pd.concat([Xtr, Xva], ignore_index=True)
    y_fit = np.concatenate([ytr, yva])
    base = make_pipeline(_estimator(best_name, best["params"]),
                         scale_numeric=(best_name == "logistic_regression"))
    calibrated = CalibratedClassifierCV(base, method="isotonic", cv=5)
    calibrated.fit(X_fit, y_fit)

    val_cal = calibrated.predict_proba(Xva)[:, 1]
    test_cal = calibrated.predict_proba(Xte)[:, 1]
    test_uncal = np.load(run_dir / f"{best_name}.npz")["test_pred"]
    test_metrics = metrics.classification_metrics(yte, test_cal)
    test_metrics["ece"] = metrics.expected_calibration_error(yte, test_cal)
    test_metrics["ece_uncalibrated"] = metrics.expected_calibration_error(yte, test_uncal)
    test_metrics["precision_at_10pct"] = metrics.precision_at_k(yte, test_cal, 0.10)["precision"]
    test_metrics["lift_at_10pct"] = metrics.precision_at_k(yte, test_cal, 0.10)["lift"]

    scores = df[["customer_id", "split", "arm", "treatment", "conversion", "visit", "spend"]].copy()
    scores["p_response"] = np.nan
    scores.loc[scores.split == "test", "p_response"] = test_cal
    scores.loc[scores.split == "val", "p_response"] = val_cal
    scores.loc[scores.split == "train", "p_response"] = calibrated.predict_proba(Xtr)[:, 1]
    scores["p_response_uncalibrated"] = np.nan
    scores.loc[scores.split == "test", "p_response_uncalibrated"] = test_uncal
    scores.to_parquet(settings.paths.resolve("artifacts/scores_predictive.parquet"), index=False)

    fig_dir = settings.paths.resolve(settings.paths.figures_dir)
    colors = {"logistic_regression": "#7F7F7F", "random_forest": "#2E75B6",
              "lightgbm": "#1F4E79", "xgboost": "#C55A11"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for name in FAMILIES:
        pred = np.load(run_dir / f"{name}.npz")["test_pred"]
        fpr, tpr, _ = roc_curve(yte, pred)
        axes[0].plot(fpr, tpr, lw=1.8, color=colors[name],
                     label=f"{name.replace('_', ' ')} (AUC {checkpoints[name]['test']['roc_auc']:.3f})")
        prec, rec, _ = precision_recall_curve(yte, pred)
        axes[1].plot(rec, prec, lw=1.8, color=colors[name],
                     label=f"{name.replace('_', ' ')} (PR-AUC {checkpoints[name]['test']['pr_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color="#BFBFBF", lw=1)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curves, held-out test set")
    axes[1].axhline(yte.mean(), ls="--", color="#BFBFBF", lw=1, label=f"base rate {yte.mean():.2%}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall curves, held-out test set")
    for ax in axes:
        ax.legend(fontsize=8)
    style.save(fig, fig_dir / "08_predictive_curves.png")

    frac, mean_pred = calibration_curve(yte, test_cal, n_bins=10, strategy="quantile")
    frac_u, mean_pred_u = calibration_curve(yte, test_uncal, n_bins=10, strategy="quantile")
    top = max(frac.max(), frac_u.max())
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.plot([0, top], [0, top], ls="--", color="#BFBFBF", lw=1, label="Perfect calibration")
    ax.plot(mean_pred_u, frac_u, marker="o", lw=1.5, color="#8C8C8C", label="Raw model")
    ax.plot(mean_pred, frac, marker="o", lw=1.8, color=style.PALETTE["accent"], label="Isotonic-calibrated")
    ax.set_xlabel("Mean predicted conversion probability")
    ax.set_ylabel("Observed conversion rate")
    ax.set_title(f"Calibration, {best_name.replace('_', ' ')} (test set)")
    ax.legend(fontsize=8)
    style.save(fig, fig_dir / "09_calibration.png")

    imp = _importance(calibrated).head(15)
    imp.to_csv(settings.paths.resolve(settings.paths.tables_dir) / "11_feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.4, 5))
    ax.barh(imp["feature"][::-1], imp["importance"][::-1], color=style.PALETTE["accent"])
    ax.set_xlabel("Relative importance")
    ax.set_title(f"Feature importance - {best_name.replace('_', ' ')}")
    style.save(fig, fig_dir / "10_feature_importance.png")

    comparison = pd.DataFrame(
        [
            {
                "model": name,
                "cv_pr_auc": checkpoints[name]["cv_pr_auc"] if checkpoints[name]["cv_pr_auc"] is not None else float("nan"),
                "val_pr_auc": checkpoints[name]["val"]["pr_auc"],
                "val_roc_auc": checkpoints[name]["val"]["roc_auc"],
                "test_pr_auc": checkpoints[name]["test"]["pr_auc"],
                "test_roc_auc": checkpoints[name]["test"]["roc_auc"],
                "test_log_loss": checkpoints[name]["test"]["log_loss"],
                "test_precision_at_10pct": checkpoints[name]["test"]["precision"],
            }
            for name in FAMILIES
        ]
    ).sort_values("val_pr_auc", ascending=False)
    comparison.round(6).to_csv(
        settings.paths.resolve(settings.paths.tables_dir) / "12_model_comparison.csv", index=False)

    results = {
        "selected_model": best_name,
        "selection_metric": "validation PR-AUC",
        "models": checkpoints,
        "calibrated_selected_model": {
            "test": test_metrics,
            "val": metrics.classification_metrics(yva, val_cal),
        },
        "test_base_rate": float(yte.mean()),
        "test_positives": int(yte.sum()),
        "top_features": imp.head(10).to_dict(orient="records"),
    }
    (settings.paths.resolve("artifacts/predictive_results.json")).write_text(
        json.dumps(results, indent=2, default=float))
    print(f"[predictive] selected {best_name}: test PR-AUC={test_metrics['pr_auc']:.4f} "
          f"ROC-AUC={test_metrics['roc_auc']:.4f}", flush=True)
    return results


def run(settings: Settings, models: list[str] | None = None) -> Dict:
    """Tune the requested families, or finalise when none are named."""
    if models:
        for name in models:
            tune_and_store(name, settings)
        return {"tuned": models}
    return finalize(settings)

# The fold count and seed come from config/config.yaml.
