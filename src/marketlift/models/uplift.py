"""Causal machine learning: estimating incremental campaign response.

Five estimators are implemented, all predicting the same quantity: the effect of
receiving an e-mail on the probability of conversion for a given customer,
tau(x) = P(Y=1 | T=1, X=x) - P(Y=1 | T=0, X=x).

* S-learner            one outcome model with treatment as a feature
* T-learner            separate outcome models per arm
* X-learner            imputed individual effects with propensity weighting
* DR-learner           cross-fitted doubly robust pseudo-outcomes
* Causal forest        EconML CausalForestDML (honest, orthogonal, non-parametric)

Each learner is checkpointed because the whole set does not fit in one process
budget on a single-core machine; ``finalize`` evaluates the stored scores.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.model_selection import KFold, StratifiedKFold

from marketlift.config import Settings
from marketlift.data.ingest import load_processed
from marketlift.models.common import feature_frame, make_preprocessor, split_frames

LEARNERS = ["s_learner", "t_learner", "x_learner", "dr_learner", "causal_forest"]

LGBM_CLF = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=60,
                subsample=0.9, subsample_freq=1, colsample_bytree=0.9, reg_lambda=1.0,
                n_jobs=-1, random_state=42, verbose=-1)
LGBM_REG = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=60,
                subsample=0.9, subsample_freq=1, colsample_bytree=0.9, reg_lambda=1.0,
                n_jobs=-1, random_state=42, verbose=-1)


def _dir(settings: Settings) -> Path:
    d = settings.paths.resolve("artifacts/uplift_runs")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _matrices(settings: Settings):
    """One-hot encoded design matrices.

    Tree learners get a numeric matrix rather than pandas categorical dtypes so
    that every estimator (including EconML's forest) receives identical input.
    """
    df = load_processed(settings)
    parts = split_frames(df)
    prep = make_preprocessor().fit(feature_frame(parts["train"]))
    import re
    names = [re.sub(r"[^0-9a-zA-Z_]+", "_", n.replace("num__", "").replace("cat__", ""))
             for n in prep.get_feature_names_out()]
    out = {}
    for split in ["train", "val", "test"]:
        X = pd.DataFrame(prep.transform(feature_frame(parts[split])), columns=names)
        out[split] = {
            "X": X,
            "t": parts[split]["treatment"].to_numpy().astype(int),
            "y": parts[split]["conversion"].to_numpy().astype(int),
            "visit": parts[split]["visit"].to_numpy().astype(int),
            "spend": parts[split]["spend"].to_numpy().astype(float),
        }
    return df, out


def fit_s_learner(X, t, y):
    Xt = X.copy()
    Xt["treatment"] = t
    model = LGBMClassifier(**LGBM_CLF).fit(Xt, y)

    def predict(Xp):
        X1 = Xp.copy(); X1["treatment"] = 1
        X0 = Xp.copy(); X0["treatment"] = 0
        return model.predict_proba(X1)[:, 1] - model.predict_proba(X0)[:, 1]

    return predict


def fit_t_learner(X, t, y):
    m1 = LGBMClassifier(**LGBM_CLF).fit(X[t == 1], y[t == 1])
    m0 = LGBMClassifier(**LGBM_CLF).fit(X[t == 0], y[t == 0])
    return lambda Xp: m1.predict_proba(Xp)[:, 1] - m0.predict_proba(Xp)[:, 1]


def fit_x_learner(X, t, y, seed: int = 42):
    m1 = LGBMClassifier(**LGBM_CLF).fit(X[t == 1], y[t == 1])
    m0 = LGBMClassifier(**LGBM_CLF).fit(X[t == 0], y[t == 0])
    # Both outcome models score every customer, so the imputed effect uses each
    # customer's observed outcome against the counterfactual model.
    p1_all = m1.predict_proba(X)[:, 1]
    p0_all = m0.predict_proba(X)[:, 1]
    d1 = y[t == 1] - p0_all[t == 1]          # treated: observed minus control model
    d0 = p1_all[t == 0] - y[t == 0]          # control: treated model minus observed
    tau1 = LGBMRegressor(**{**LGBM_REG, "random_state": seed}).fit(X[t == 1], d1)
    tau0 = LGBMRegressor(**{**LGBM_REG, "random_state": seed + 1}).fit(X[t == 0], d0)
    e = float(t.mean())                      # propensity is constant under randomisation

    def predict(Xp):
        return e * tau0.predict(Xp) + (1 - e) * tau1.predict(Xp)

    return predict


def fit_dr_learner(X, t, y, seed: int = 42, n_folds: int = 4):
    """Cross-fitted doubly robust learner (binary outcome, probability scale)."""
    m1_hat = np.zeros(len(y))
    m0_hat = np.zeros(len(y))
    kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr, te in kf.split(X, t):
        m1 = LGBMClassifier(**LGBM_CLF).fit(X.iloc[tr][t[tr] == 1], y[tr][t[tr] == 1])
        m0 = LGBMClassifier(**LGBM_CLF).fit(X.iloc[tr][t[tr] == 0], y[tr][t[tr] == 0])
        m1_hat[te] = m1.predict_proba(X.iloc[te])[:, 1]
        m0_hat[te] = m0.predict_proba(X.iloc[te])[:, 1]
    e = float(t.mean())
    psi = (
        m1_hat - m0_hat
        + t * (y - m1_hat) / e
        - (1 - t) * (y - m0_hat) / (1 - e)
    )
    final = LGBMRegressor(**LGBM_REG).fit(X, psi)
    return lambda Xp: final.predict(Xp)


def fit_causal_forest(X, t, y, seed: int = 42, n_estimators: int = 300):
    from econml.dml import CausalForestDML

    est = CausalForestDML(
        model_y=LGBMRegressor(**{**LGBM_REG, "n_estimators": 200}),
        model_t=LGBMClassifier(**{**LGBM_CLF, "n_estimators": 200}),
        discrete_treatment=True,
        n_estimators=n_estimators,
        min_samples_leaf=40,
        max_depth=None,
        cv=3,
        random_state=seed,
        inference=True,
    )
    est.fit(y, t, X=X)
    return lambda Xp: est.effect(Xp)


FITTERS = {
    "s_learner": fit_s_learner,
    "t_learner": fit_t_learner,
    "x_learner": fit_x_learner,
    "dr_learner": fit_dr_learner,
    "causal_forest": fit_causal_forest,
}


def fit_and_store(name: str, settings: Settings) -> Dict:
    df, m = _matrices(settings)
    t0 = time.time()
    predict = FITTERS[name](m["train"]["X"], m["train"]["t"], m["train"]["y"])
    val_tau = predict(m["val"]["X"])
    test_tau = predict(m["test"]["X"])
    np.savez(_dir(settings) / f"{name}.npz", val_tau=val_tau, test_tau=test_tau)
    payload = {
        "name": name,
        "seconds": round(time.time() - t0, 1),
        "val_tau_mean": float(np.mean(val_tau)),
        "test_tau_mean": float(np.mean(test_tau)),
        "val_tau_std": float(np.std(val_tau)),
        "test_tau_std": float(np.std(test_tau)),
        "share_positive_test": float((test_tau > 0).mean()),
    }
    (_dir(settings) / f"{name}.json").write_text(json.dumps(payload, indent=2))
    print(f"[uplift] {name}: mean tau test={payload['test_tau_mean']:.5f} "
          f"sd={payload['test_tau_std']:.5f} ({payload['seconds']}s)", flush=True)
    return payload


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate(settings: Settings) -> Dict:
    """Compare all learners plus the propensity baseline on the held-out test set."""
    import matplotlib.pyplot as plt

    from marketlift.evaluation import metrics
    from marketlift.reporting import style

    style.set_style()
    df = load_processed(settings)
    test = df[df.split == "test"].reset_index(drop=True)
    val = df[df.split == "val"].reset_index(drop=True)
    scores = pd.read_parquet(settings.paths.resolve("artifacts/scores_predictive.parquet"))
    test = test.merge(scores[["customer_id", "p_response"]], on="customer_id", how="left")
    val = val.merge(scores[["customer_id", "p_response"]], on="customer_id", how="left")

    taus_test, taus_val = {}, {}
    for name in LEARNERS:
        arr = np.load(_dir(settings) / f"{name}.npz")
        taus_test[name] = arr["test_tau"]
        taus_val[name] = arr["val_tau"]

    y, t = test["conversion"].to_numpy(), test["treatment"].to_numpy()
    p_treat = float(t.mean())
    scores_all = {"propensity": test["p_response"].to_numpy(), **taus_test}

    rows = []
    for name, score in scores_all.items():
        row = {"strategy": name}
        for k in [0.05, 0.10, 0.20, 0.30, 0.50]:
            row[f"uplift_at_{int(k*100)}pct"] = metrics.uplift_at_k(y, t, score, k)
            row[f"incr_conv_per_1000_at_{int(k*100)}pct"] = metrics.uplift_at_k(y, t, score, k) * 1000
        row["qini"] = metrics.qini_coefficient(y, t, score)
        row["auuc_per_1000"] = metrics.auuc(y, t, score)
        row["policy_value_ipw_top20"] = metrics.policy_value_ipw(
            y, t, np.argsort(-score) < int(0.2 * len(y)), p_treat)
        row["mean_score"] = float(np.mean(score))
        rows.append(row)
    comparison = pd.DataFrame(rows)

    # Paired bootstrap for the two headline metrics, propensity as the reference.
    boot_qini = metrics.bootstrap_curves(y, t, scores_all, metrics.qini_coefficient,
                                         n_boot=200, seed=settings.split.seed)
    boot_u20 = metrics.bootstrap_curves(
        y, t, scores_all, metrics.uplift_at_k, n_boot=200, seed=settings.split.seed, k=0.2)
    comparison["qini_ci_low"] = comparison["strategy"].map(lambda s: boot_qini[s]["ci_low"])
    comparison["qini_ci_high"] = comparison["strategy"].map(lambda s: boot_qini[s]["ci_high"])
    comparison["uplift20_ci_low"] = comparison["strategy"].map(lambda s: boot_u20[s]["ci_low"])
    comparison["uplift20_ci_high"] = comparison["strategy"].map(lambda s: boot_u20[s]["ci_high"])
    comparison = comparison.sort_values("qini", ascending=False)
    comparison.round(6).to_csv(
        settings.paths.resolve(settings.paths.tables_dir) / "13_uplift_model_comparison.csv", index=False)

    # Treatment-effect calibration: deciles of predicted tau vs IPW-observed uplift.
    best = comparison.iloc[0]["strategy"]
    tau_best = scores_all[best]
    dec = pd.qcut(pd.Series(tau_best).rank(method="first"), 10, labels=False)
    calib = pd.DataFrame({"decile": dec, "y": y, "t": t, "tau": tau_best})
    calib_rows = []
    for d, g in calib.groupby("decile"):
        ipw = metrics.policy_value_ipw(g["y"].to_numpy(), g["t"].to_numpy(),
                                       np.ones(len(g), dtype=bool), p_treat)
        calib_rows.append({"decile": int(d) + 1, "n": len(g),
                           "mean_predicted_tau": float(g["tau"].mean()),
                           "observed_uplift_ipw": ipw})
    calib_df = pd.DataFrame(calib_rows)
    calib_df.round(6).to_csv(
        settings.paths.resolve(settings.paths.tables_dir) / "14_tau_calibration.csv", index=False)

    # ATE from each learner vs the experimental ATE.
    experimental_ate = float(df[df.treatment == 1]["conversion"].mean()
                             - df[df.treatment == 0]["conversion"].mean())
    ate_table = pd.DataFrame([
        {"model": name,
         "mean_tau_test": float(np.mean(taus_test[name])),
         "mean_tau_val": float(np.mean(taus_val[name])),
         "experimental_ate_full_sample": experimental_ate}
        for name in LEARNERS
    ])
    ate_table.round(6).to_csv(
        settings.paths.resolve(settings.paths.tables_dir) / "15_ate_recovery.csv", index=False)

    # ----------------------------- figures ----------------------------- #
    fig_dir = settings.paths.resolve(settings.paths.figures_dir)
    colors = {"propensity": "#8C8C8C", "s_learner": "#2E75B6", "t_learner": "#548235",
              "x_learner": "#BF8F00", "dr_learner": "#7030A0", "causal_forest": "#C00000"}
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for name, score in scores_all.items():
        curve = metrics.qini_curve(y, t, score)
        ax.plot(curve["depth"], curve["qini"] * 100, lw=1.8, color=colors.get(name),
                label=f"{name.replace('_', ' ')} (qini {metrics.qini_coefficient(y, t, score)*100:.3f})")
    ax.plot([0, 1], [0, experimental_ate * 100], ls="--", color="#BFBFBF", lw=1.2,
            label="Random targeting")
    ax.set_xlabel("Share of customers targeted")
    ax.set_ylabel("Cumulative incremental conversion rate (pp)")
    ax.set_title("Qini curves on the held-out randomised test set")
    ax.legend(fontsize=7.6)
    style.save(fig, fig_dir / "11_qini_curves.png")

    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    k_cols = ["uplift_at_10pct", "uplift_at_20pct", "uplift_at_30pct"]
    xpos = np.arange(len(comparison))
    width = 0.26
    for i, col in enumerate(k_cols):
        ax.bar(xpos + (i - 1) * width, comparison[col] * 100, width=width,
               label=col.replace("uplift_at_", "top ").replace("pct", "%"),
               color=["#9DC3E6", "#2E75B6", "#1F4E79"][i])
    ax.set_xticks(xpos)
    ax.set_xticklabels([s.replace("_", " ") for s in comparison["strategy"]], rotation=15)
    ax.set_ylabel("Incremental conversion rate (pp)")
    ax.set_title("Incremental conversion rate among targeted customers")
    ax.legend(fontsize=8)
    style.save(fig, fig_dir / "12_uplift_at_k.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].hist(tau_best * 100, bins=50, color=style.PALETTE["accent"], edgecolor="white")
    axes[0].axvline(0, color=style.PALETTE["highlight"], ls="--", lw=1)
    axes[0].set_title(f"Predicted individual effects, {best.replace('_', ' ')}")
    axes[0].set_xlabel("Predicted effect on conversion (pp)")
    axes[0].set_ylabel("Customers")
    axes[1].plot(calib_df["mean_predicted_tau"] * 100, calib_df["observed_uplift_ipw"] * 100,
                 marker="o", color=style.PALETTE["accent"], lw=1.6)
    lim = max(abs(calib_df[["mean_predicted_tau", "observed_uplift_ipw"]].max())) * 100
    axes[1].plot([0, lim], [0, lim], ls="--", color="#BFBFBF", lw=1, label="Perfect calibration")
    axes[1].set_xlabel("Mean predicted effect in decile (pp)")
    axes[1].set_ylabel("Observed IPW uplift in decile (pp)")
    axes[1].set_title("Treatment-effect calibration by decile")
    axes[1].legend(fontsize=8)
    style.save(fig, fig_dir / "13_tau_distribution_calibration.png")

    # Scores for downstream policy analysis.
    out = df[["customer_id", "split", "arm", "treatment", "conversion", "visit", "spend"]].copy()
    out = out.merge(scores[["customer_id", "p_response"]], on="customer_id", how="left")
    for name in LEARNERS:
        arr = np.load(_dir(settings) / f"{name}.npz")
        out[f"tau_{name}"] = np.nan
        out.loc[out.split == "val", f"tau_{name}"] = arr["val_tau"]
        out.loc[out.split == "test", f"tau_{name}"] = arr["test_tau"]
    out.to_parquet(settings.paths.resolve("artifacts/scores_uplift.parquet"), index=False)

    results = {
        "best_model_by_qini": best,
        "experimental_ate": experimental_ate,
        "comparison": comparison.replace({np.nan: None}).to_dict(orient="records"),
        "bootstrap_qini": boot_qini,
        "bootstrap_uplift20": boot_u20,
        "tau_calibration": calib_df.to_dict(orient="records"),
        "ate_recovery": ate_table.to_dict(orient="records"),
        "learner_runs": {n: json.loads((_dir(settings) / f"{n}.json").read_text()) for n in LEARNERS},
        "test_size": int(len(test)),
        "test_positives": int(y.sum()),
    }
    (settings.paths.resolve("artifacts/uplift_results.json")).write_text(
        json.dumps(results, indent=2, default=float))
    print(f"[uplift] best by qini: {best}; comparison:\n{comparison[['strategy','qini','uplift_at_20pct']].to_string()}", flush=True)
    return results


def run(settings: Settings, models: list[str] | None = None) -> Dict:
    if models:
        for name in models:
            fit_and_store(name, settings)
        return {"fitted": models}
    return evaluate(settings)
