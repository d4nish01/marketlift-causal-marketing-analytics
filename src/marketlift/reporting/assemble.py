"""Assemble dashboard-ready extracts and a single metrics summary.

The dashboard, the Excel workbook and the Power BI assets all read these files,
so there is exactly one place where a number can come from.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from marketlift.config import Settings


def run(settings: Settings) -> dict:
    data_dir = settings.paths.resolve("dashboard/data")
    data_dir.mkdir(parents=True, exist_ok=True)
    tab = settings.paths.resolve(settings.paths.tables_dir)
    art = settings.paths.resolve(settings.paths.artifacts_dir)

    customers = pd.read_parquet(settings.paths.resolve(settings.data.parquet_path))
    scores = pd.read_parquet(art / "scores_uplift.parquet")

    customers.to_csv(data_dir / "customers.csv", index=False)
    scores.to_csv(data_dir / "scores.csv", index=False)

    exports = {
        "arm_outcomes": tab / "04_arm_outcomes.csv",
        "segment_performance": tab / "segment_performance.csv",
        "model_comparison": tab / "12_model_comparison.csv",
        "uplift_comparison": tab / "13_uplift_model_comparison.csv",
        "strategy_comparison": tab / "16_strategy_comparison.csv",
        "budget_curve": tab / "17_budget_curve.csv",
        "sensitivity_net": tab / "18_sensitivity_net.csv",
        "tau_calibration": tab / "14_tau_calibration.csv",
    }
    for name, path in exports.items():
        if path.exists():
            pd.read_csv(path).to_csv(data_dir / f"{name}.csv", index=False)

    stats = json.loads((art / "stats_results.json").read_text())
    pred = json.loads((art / "predictive_results.json").read_text())
    uplift = json.loads((art / "uplift_results.json").read_text())
    policy = json.loads((art / "policy_results.json").read_text())
    eda = json.loads((art / "eda_summary.json").read_text())

    def arm(outcome: str, arm_name: str, key: str) -> float:
        row = [r for r in stats["arm_effects"] if r["outcome"] == outcome and r["arm"] == arm_name][0]
        return row[key]

    summary = {
        "customers": eda["customers"],
        "conversions": eda["conversions"],
        "visits": eda["visits"],
        "campaign_revenue": eda["campaign_revenue_total"],
        "control_conversion_rate": arm("conversion", "mens_email", "rate_control"),
        "mens_conversion_rate": arm("conversion", "mens_email", "rate_treated"),
        "mens_abs_lift_pp": arm("conversion", "mens_email", "abs_diff") * 100,
        "mens_rel_lift": arm("conversion", "mens_email", "rel_lift"),
        "mens_p_value": arm("conversion", "mens_email", "p_value"),
        "womens_conversion_rate": arm("conversion", "womens_email", "rate_treated"),
        "womens_abs_lift_pp": arm("conversion", "womens_email", "abs_diff") * 100,
        "womens_rel_lift": arm("conversion", "womens_email", "rel_lift"),
        "womens_p_value": arm("conversion", "womens_email", "p_value"),
        "pooled_ate_pp": uplift["experimental_ate"] * 100,
        "pooled_ate_ci_pp": [stats["bootstrap"]["conversion"]["ci_low"] * 100,
                             stats["bootstrap"]["conversion"]["ci_high"] * 100],
        "predictive_model": pred["selected_model"],
        "predictive_test": {k: pred["calibrated_selected_model"]["test"][k]
                            for k in ["roc_auc", "pr_auc", "ece", "precision_at_10pct", "lift_at_10pct"]},
        "best_uplift_model": uplift["best_model_by_qini"],
        "uplift_vs_propensity_top20": {
            "uplift": policy["top20_uplift"]["policy_value"],
            "propensity": policy["top20_propensity"]["policy_value"],
            "uplift_ci": [policy["top20_uplift"]["ci_low"], policy["top20_uplift"]["ci_high"]],
        },
        "policy_assumptions": policy["assumptions"],
        "strategy_summary": policy["strategy_summary"],
        "top_20pct_value_share": eda["top_20pct_value_share"],
        "avg_order_value": eda["avg_order_value_converters"],
    }
    (art / "metrics_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"[reports] wrote {len(list(data_dir.glob('*.csv')))} dashboard extracts and metrics_summary.json")
    return summary
