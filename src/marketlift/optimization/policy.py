"""Marketing decision layer: targeting strategies, budgets and sensitivity.

Two layers are kept strictly apart:

*Measured* - incremental conversions per 1,000 customers targeted, estimated
with inverse-propensity weighting on the randomised test set. No financial
assumption enters this layer.
*Modelled* - revenue, gross profit, cost and ROI, which require business
assumptions (e-mail cost, gross margin, average order value). Every output row
carries the assumptions that produced it, and the sensitivity grid shows how the
recommendation moves when they change.
"""
from __future__ import annotations

import json
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from marketlift.config import Settings
from marketlift.evaluation import metrics
from marketlift.reporting import style

K_GRID = np.round(np.arange(0.05, 1.0001, 0.05), 2)
STRATEGIES = ["no_campaign", "everyone", "random", "propensity", "uplift"]


def _load(settings: Settings) -> pd.DataFrame:
    scores = pd.read_parquet(settings.paths.resolve("artifacts/scores_uplift.parquet"))
    test = scores[scores.split == "test"].reset_index(drop=True)
    uplift_results = json.loads(settings.paths.resolve("artifacts/uplift_results.json").read_text())
    best = uplift_results["best_model_by_qini"]
    test["uplift_score"] = test[f"tau_{best}"]
    test.attrs["best_model"] = best
    return test


def _policy_curve(df: pd.DataFrame, k_grid=K_GRID) -> pd.DataFrame:
    """Measured incremental conversion rate by targeting fraction and strategy."""
    y = df["conversion"].to_numpy()
    t = df["treatment"].to_numpy()
    p_treat = float(t.mean())
    ate = metrics.policy_value_ipw(y, t, np.ones(len(df), dtype=bool), p_treat)
    rng = np.random.default_rng(42)
    rows = []
    for k in k_grid:
        n = max(int(round(len(df) * k)), 1)
        rows.append({"k": float(k), "strategy": "no_campaign", "incr_conv_rate": 0.0,
                     "n_targeted": 0})
        rows.append({"k": float(k), "strategy": "everyone", "incr_conv_rate": ate,
                     "n_targeted": len(df)})
        rows.append({"k": float(k), "strategy": "random", "incr_conv_rate": ate,
                     "n_targeted": n})
        for strategy, col in [("propensity", "p_response"), ("uplift", "uplift_score")]:
            order = np.argsort(-df[col].to_numpy())
            mask = np.zeros(len(df), dtype=bool)
            mask[order[:n]] = True
            rows.append({"k": float(k), "strategy": strategy,
                         "incr_conv_rate": metrics.policy_value_ipw(y, t, mask, p_treat),
                         "n_targeted": n})
    return pd.DataFrame(rows)


def _economics(curve: pd.DataFrame, settings: Settings, cost: float, margin: float,
               aov: float) -> pd.DataFrame:
    out = curve.copy()
    out["incremental_conversions"] = out["incr_conv_rate"] * out["n_targeted"]
    out["incremental_revenue"] = out["incremental_conversions"] * aov
    out["gross_profit"] = out["incremental_revenue"] * margin
    out["campaign_cost"] = out["n_targeted"] * cost
    out["net_contribution"] = out["gross_profit"] - out["campaign_cost"]
    out["roi"] = np.where(out["campaign_cost"] > 0,
                          out["net_contribution"] / out["campaign_cost"].replace(0, np.nan), np.nan)
    out["cost_per_incr_conversion"] = np.where(
        out["incremental_conversions"] > 0,
        out["campaign_cost"] / out["incremental_conversions"].replace(0, np.nan), np.nan)
    return out


def run(settings: Settings) -> Dict:
    style.set_style()
    df = _load(settings)
    best_model = df.attrs["best_model"]
    b = settings.business
    # Average order value from all observed conversions (full randomised sample),
    # not just the test split, so the financial layer does not inherit test noise.
    all_rows = pd.read_parquet(settings.paths.resolve("artifacts/scores_uplift.parquet"))
    aov = float(all_rows.loc[all_rows["spend"] > 0, "spend"].mean())

    curve = _policy_curve(df)
    econ = _economics(curve, settings, b.email_cost_usd, b.gross_margin_rate, aov)
    econ["email_cost_usd"] = b.email_cost_usd
    econ["gross_margin_rate"] = b.gross_margin_rate
    econ["aov_usd"] = aov
    econ.round(6).to_csv(settings.paths.resolve(settings.paths.tables_dir) / "17_budget_curve.csv",
                         index=False)

    # Best targeting fraction per strategy under the baseline assumptions.
    best_rows = []
    for strategy in ["everyone", "random", "propensity", "uplift"]:
        sub = econ[econ.strategy == strategy]
        # "Everyone" is a single decision (reach = 100%), not a curve over k.
        top = sub.loc[sub["k"].idxmax()] if strategy == "everyone" else sub.loc[sub["net_contribution"].idxmax()]
        best_rows.append({
            "strategy": strategy,
            "optimal_k": float(top["k"]),
            "n_targeted": int(top["n_targeted"]),
            "incr_conv_rate": float(top["incr_conv_rate"]),
            "incremental_conversions": float(top["incremental_conversions"]),
            "incremental_revenue": float(top["incremental_revenue"]),
            "campaign_cost": float(top["campaign_cost"]),
            "net_contribution": float(top["net_contribution"]),
            "roi": float(top["roi"]) if pd.notna(top["roi"]) else None,
            "cost_per_incr_conversion": float(top["cost_per_incr_conversion"]),
        })
    best_rows.insert(0, {"strategy": "no_campaign", "optimal_k": 0.0, "n_targeted": 0,
                         "incr_conv_rate": 0.0, "incremental_conversions": 0.0,
                         "incremental_revenue": 0.0, "campaign_cost": 0.0,
                         "net_contribution": 0.0, "roi": None,
                         "cost_per_incr_conversion": None})
    summary = pd.DataFrame(best_rows)
    summary["email_cost_usd"] = b.email_cost_usd
    summary["gross_margin_rate"] = b.gross_margin_rate
    summary.round(4).to_csv(
        settings.paths.resolve(settings.paths.tables_dir) / "16_strategy_comparison.csv", index=False)

    # Head-to-head at a fixed 20% budget for the report narrative.
    fixed = econ[np.isclose(econ["k"], 0.20)].copy()
    fixed.round(4).to_csv(settings.paths.resolve(settings.paths.tables_dir) / "16b_strategy_at_20pct.csv",
                          index=False)

    # Sensitivity: net contribution of the uplift strategy across cost x margin.
    costs = b.sensitivity["email_cost_usd"]
    margins = b.sensitivity["gross_margin_rate"]
    net_grid = pd.DataFrame(index=[f"{c:.2f}" for c in costs], columns=[f"{m:.2f}" for m in margins],
                            dtype=float)
    k_grid = pd.DataFrame(index=net_grid.index, columns=net_grid.columns, dtype=float)
    uplift_curve = curve[curve.strategy == "uplift"]
    for c in costs:
        for m in margins:
            e = _economics(uplift_curve, settings, c, m, aov)
            best_idx = e["net_contribution"].idxmax()
            net_grid.loc[f"{c:.2f}", f"{m:.2f}"] = e.loc[best_idx, "net_contribution"]
            k_grid.loc[f"{c:.2f}", f"{m:.2f}"] = e.loc[best_idx, "k"]
    net_grid.round(2).to_csv(settings.paths.resolve(settings.paths.tables_dir) / "18_sensitivity_net.csv")
    k_grid.to_csv(settings.paths.resolve(settings.paths.tables_dir) / "19_sensitivity_optimal_k.csv")

    # Bootstrap uncertainty on the 20% uplift policy.
    y = df["conversion"].to_numpy()
    t = df["treatment"].to_numpy()
    order = np.argsort(-df["uplift_score"].to_numpy())
    mask = np.zeros(len(df), dtype=bool)
    mask[order[: int(0.2 * len(df))]] = True
    rng = np.random.default_rng(settings.split.seed)
    boot = []
    for _ in range(500):
        idx = rng.integers(0, len(df), len(df))
        if t[idx].sum() == 0 or (1 - t[idx]).sum() == 0:
            continue
        boot.append(metrics.policy_value_ipw(y[idx], t[idx], mask[idx], float(t[idx].mean())))
    boot = np.array(boot)
    uplift20 = float(metrics.policy_value_ipw(y, t, mask, float(t.mean())))
    prop_order = np.argsort(-df["p_response"].to_numpy())
    prop_mask = np.zeros(len(df), dtype=bool)
    prop_mask[prop_order[: int(0.2 * len(df))]] = True
    propensity20 = float(metrics.policy_value_ipw(y, t, prop_mask, float(t.mean())))

    # Figures
    fig_dir = settings.paths.resolve(settings.paths.figures_dir)
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    colors = {"everyone": "#8C8C8C", "random": "#BFBFBF", "propensity": "#2E75B6", "uplift": "#C00000"}
    for strategy in ["everyone", "random", "propensity", "uplift"]:
        sub = econ[econ.strategy == strategy]
        ax.plot(sub["k"], sub["net_contribution"], lw=2, marker="o", ms=3,
                color=colors[strategy], label=strategy)
    ax.axhline(0, color="#7F7F7F", lw=0.8)
    ax.set_xlabel("Share of customers targeted")
    ax.set_ylabel("Net incremental contribution (USD, test-set scale)")
    ax.set_title(f"Net contribution by targeting strategy\n(e-mail USD {b.email_cost_usd:.2f}, "
                 f"margin {b.gross_margin_rate:.0%}, AOV USD {aov:.2f})")
    ax.legend(fontsize=8)
    style.save(fig, fig_dir / "14_budget_curves.png")

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    im = ax.imshow(net_grid.values.astype(float), cmap="RdYlGn", aspect="auto",
                   vmin=-abs(net_grid.values).max(), vmax=abs(net_grid.values).max())
    ax.set_xticks(range(len(margins)))
    ax.set_xticklabels([f"{m:.0%}" for m in margins])
    ax.set_yticks(range(len(costs)))
    ax.set_yticklabels([f"${c:.2f}" for c in costs])
    for i in range(len(costs)):
        for j in range(len(margins)):
            ax.text(j, i, f"${net_grid.values[i, j]:,.0f}\n@ {k_grid.values[i, j]:.0%}",
                    ha="center", va="center", fontsize=7.5)
    ax.set_xlabel("Gross margin rate")
    ax.set_ylabel("Cost per e-mail")
    ax.set_title("Sensitivity of the uplift strategy: net contribution and optimal reach")
    fig.colorbar(im, ax=ax, label="Net contribution (USD, test-set scale)")
    style.save(fig, fig_dir / "15_sensitivity.png")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    strategies = ["propensity", "uplift"]
    vals = [propensity20 * 100, uplift20 * 100]
    errs = [[vals[0] - np.quantile(boot, 0.025) * 100, vals[1] - np.quantile(boot, 0.025) * 100],
            [np.quantile(boot, 0.975) * 100 - vals[0], np.quantile(boot, 0.975) * 100 - vals[1]]]
    bars = ax.bar(strategies, vals, color=["#2E75B6", "#C00000"], width=0.5)
    ax.errorbar(strategies, vals, yerr=errs, fmt="none", ecolor="#262626", capsize=5, lw=1.2)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f} pp", ha="center",
                va="bottom", fontsize=9)
    ax.set_ylabel("Incremental conversion rate among targeted (pp)")
    ax.set_title("Top-20% targeting: measured incremental lift with 95% bootstrap CI")
    style.save(fig, fig_dir / "16_policy_value_ci.png")

    results = {
        "best_uplift_model": best_model,
        "assumptions": {
            "email_cost_usd": b.email_cost_usd,
            "gross_margin_rate": b.gross_margin_rate,
            "avg_order_value_usd": aov,
            "breakeven_incremental_conversion_rate": b.email_cost_usd / (aov * b.gross_margin_rate),
        },
        "strategy_summary": summary.replace({np.nan: None}).to_dict(orient="records"),
        "at_20pct": fixed.replace({np.nan: None}).to_dict(orient="records"),
        "top20_uplift": {"policy_value": uplift20,
                         "ci_low": float(np.quantile(boot, 0.025)),
                         "ci_high": float(np.quantile(boot, 0.975)),
                         "n_boot": int(len(boot))},
        "top20_propensity": {"policy_value": propensity20},
        "sensitivity_net": net_grid.round(2).to_dict(),
        "sensitivity_optimal_k": k_grid.to_dict(),
        "test_customers": int(len(df)),
    }
    (settings.paths.resolve("artifacts/policy_results.json")).write_text(
        json.dumps(results, indent=2, default=float))
    print(summary[["strategy", "optimal_k", "incremental_conversions", "net_contribution", "roi"]]
          .round(3).to_string(), flush=True)
    print(f"[policy] top-20% uplift {uplift20:.4%} vs propensity {propensity20:.4%} "
          f"(CI {np.quantile(boot,0.025):.4%} to {np.quantile(boot,0.975):.4%})", flush=True)
    return results
