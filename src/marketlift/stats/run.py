"""Statistical analysis stage: balance, A/B tests, bootstrap, power, heterogeneity."""
from __future__ import annotations

import json
from typing import Dict

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from marketlift.config import Settings
from marketlift.stats import experiment as ex

BALANCE_VARS = ["recency", "history", "history_per_month", "mens", "womens", "newbie",
                "is_multichannel", "zip_code", "channel"]


def _heterogeneity_test(df: pd.DataFrame, moderator: str) -> Dict[str, float]:
    """Likelihood-ratio test for treatment-effect heterogeneity across a moderator.

    Compares a logistic model with treatment and the moderator against one that
    also includes their interaction. A small p-value means the campaign effect
    differs across levels of the moderator.
    """
    d = df.copy()
    d["y"] = d["conversion"]
    reduced = smf.logit(f"y ~ treatment + C({moderator})", data=d).fit(disp=0)
    full = smf.logit(f"y ~ treatment * C({moderator})", data=d).fit(disp=0)
    lr = 2 * (full.llf - reduced.llf)
    from scipy import stats as sps
    dof = int(full.df_model - reduced.df_model)
    p = float(sps.chi2.sf(lr, dof)) if dof > 0 else float("nan")
    return {"moderator": moderator, "lr_stat": float(lr), "df": dof, "p_value": p}


def run(df: pd.DataFrame, settings: Settings) -> dict:
    tab_dir = settings.paths.resolve(settings.paths.tables_dir)
    art_dir = settings.paths.resolve(settings.paths.artifacts_dir)
    tab_dir.mkdir(parents=True, exist_ok=True)

    # 1. Randomisation balance
    balance = ex.balance_table(df, BALANCE_VARS)
    balance.round(5).to_csv(tab_dir / "07_balance_table.csv", index=False)

    # 2. Arm effects on all three outcomes
    effects = ex.arm_effect_table(df)
    effects.round(6).to_csv(tab_dir / "08_arm_effects.csv", index=False)

    # 2b. Head-to-head comparison of the two creatives.
    mens = df[df.arm == "mens_email"]
    womens = df[df.arm == "womens_email"]
    pairwise = pd.DataFrame([
        {"comparison": "mens_email vs womens_email", "outcome": "conversion",
         **ex.two_proportion_test(int(mens.conversion.sum()), len(mens),
                                  int(womens.conversion.sum()), len(womens))},
        {"comparison": "mens_email vs womens_email", "outcome": "visit",
         **ex.two_proportion_test(int(mens.visit.sum()), len(mens),
                                  int(womens.visit.sum()), len(womens))},
    ])
    pairwise.round(6).to_csv(tab_dir / "08b_creative_comparison.csv", index=False)

    # 3. Bootstrap uncertainty for the pooled treatment effect
    boot = {
        "conversion": ex.bootstrap_diff(df, "conversion", n_boot=5_000, seed=settings.split.seed),
        "visit": ex.bootstrap_diff(df, "visit", n_boot=5_000, seed=settings.split.seed),
        "spend": ex.bootstrap_diff(df, "spend", n_boot=5_000, seed=settings.split.seed),
    }

    # 4. Power analysis at the realised sample sizes
    control = df[df.arm == "control"]
    p0 = float(control["conversion"].mean())
    treated = df[df.treatment == 1]
    p1 = float(treated["conversion"].mean())
    power = {
        "control_rate": p0,
        "treated_rate": p1,
        "achieved_power_observed_effect": ex.achieved_power(p0, p1, len(control), len(treated)),
        "minimum_detectable_effect_abs": ex.minimum_detectable_effect(p0, len(control), len(treated)),
        "minimum_detectable_effect_rel": ex.minimum_detectable_effect(p0, len(control), len(treated)) / p0,
        "required_n_per_arm_for_20pct_lift": ex.required_sample_size(p0, p0 * 1.2),
        "required_n_per_arm_for_50pct_lift": ex.required_sample_size(p0, p0 * 1.5),
    }

    # 5. Segment effects with multiple-comparison correction
    seg_tables = {}
    for dim in ["value_tier", "recency_band", "channel", "zip_code"]:
        t = ex.segment_effect_table(df, dim)
        t.round(6).to_csv(tab_dir / f"09_segment_effects_{dim}.csv", index=False)
        seg_tables[dim] = t

    df = df.copy()
    df["affinity"] = np.select(
        [df["mens"].eq(1) & df["womens"].eq(0),
         df["womens"].eq(1) & df["mens"].eq(0),
         df["mens"].eq(1) & df["womens"].eq(1)],
        ["Men's only", "Women's only", "Both categories"], default="Neither")
    aff = ex.segment_effect_table(df, "affinity")
    aff.round(6).to_csv(tab_dir / "09_segment_effects_affinity.csv", index=False)
    seg_tables["affinity"] = aff

    # 6. Heterogeneity tests
    het = [_heterogeneity_test(df, m) for m in ["value_tier", "recency_band", "channel", "zip_code", "affinity"]]
    pd.DataFrame(het).round(6).to_csv(tab_dir / "10_heterogeneity_tests.csv", index=False)

    # 7. Spend decomposition: incremental revenue = incremental conversions x AOV
    aov = float(df.loc[df.spend > 0, "spend"].mean())
    conv_effect = float(effects.query("arm == 'mens_email' and outcome == 'conversion'")["abs_diff"].iloc[0])
    spend_effect = float(effects.query("arm == 'mens_email' and outcome == 'spend'")["abs_diff"].iloc[0])

    results = {
        "arm_effects": effects.replace({np.nan: None}).to_dict(orient="records"),
        "creative_comparison": pairwise.replace({np.nan: None}).to_dict(orient="records"),
        "bootstrap": boot,
        "power": power,
        "heterogeneity": het,
        "spend_decomposition": {
            "avg_order_value": aov,
            "mens_incremental_conversions_per_customer": conv_effect,
            "mens_incremental_revenue_per_customer": spend_effect,
            "implied_aov_from_effects": spend_effect / conv_effect if conv_effect else None,
        },
        "segment_effects": {
            dim: t.replace({np.nan: None}).to_dict(orient="records") for dim, t in seg_tables.items()
        },
        "balance_max_abs_smd": float(balance["abs_smd"].max()),
    }
    (art_dir / "stats_results.json").write_text(json.dumps(results, indent=2, default=float))
    return results
