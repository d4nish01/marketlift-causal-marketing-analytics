"""Re-derive every headline claim from the raw data and assert it matches.

This is the integrity check for the project's central promise: nothing in the
README, reports or resume bullets is typed by hand. Run it after the pipeline:

    python scripts/verify_claims.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from marketlift.evaluation import metrics  # noqa: E402

TOL = 5e-4


def check(name: str, computed: float, claimed: float, tol: float = TOL) -> bool:
    ok = abs(computed - claimed) <= tol
    print(f"{'PASS' if ok else 'FAIL'}  {name:<52} computed={computed:.6f} claimed={claimed:.6f}")
    return ok


def main() -> int:
    df = pd.read_parquet(ROOT / "data/processed/customers.parquet")
    uplift = json.loads((ROOT / "artifacts/uplift_results.json").read_text())
    policy = json.loads((ROOT / "artifacts/policy_results.json").read_text())
    pred = json.loads((ROOT / "artifacts/predictive_results.json").read_text())
    scores = pd.read_parquet(ROOT / "artifacts/scores_uplift.parquet")

    ctrl = df[df.arm == "control"]
    mens = df[df.arm == "mens_email"]
    womens = df[df.arm == "womens_email"]
    ok = True

    ok &= check("customers", len(df), 64000, 0)
    ok &= check("conversions", df.conversion.sum(), 578, 0)
    ok &= check("control conversion rate", ctrl.conversion.mean(), 0.005726)
    ok &= check("men's conversion rate", mens.conversion.mean(), 0.012531)
    ok &= check("women's conversion rate", womens.conversion.mean(), 0.008837)
    ok &= check("men's absolute lift (pp)", (mens.conversion.mean() - ctrl.conversion.mean()) * 100, 0.6805)
    ok &= check("men's relative lift", mens.conversion.mean() / ctrl.conversion.mean() - 1, 1.1884, 1e-3)
    ok &= check("pooled ATE (pp)", (df[df.treatment == 1].conversion.mean() - ctrl.conversion.mean()) * 100, 0.4955)

    top20 = df.history.sort_values(ascending=False).head(int(0.2 * len(df))).sum() / df.history.sum()
    ok &= check("top-20% historical value share", top20, 0.5372, 1e-3)

    test = scores[scores.split == "test"]
    y, t = test.conversion.to_numpy(), test.treatment.to_numpy()
    qini_s = metrics.qini_coefficient(y, t, test.tau_s_learner.to_numpy())
    qini_p = metrics.qini_coefficient(y, t, test.p_response.to_numpy())
    ok &= check("S-learner qini", qini_s, uplift["comparison"][0]["qini"] if uplift["comparison"][0]["strategy"] == "s_learner" else
                [r for r in uplift["comparison"] if r["strategy"] == "s_learner"][0]["qini"])
    ok &= check("propensity qini", qini_p, [r for r in uplift["comparison"] if r["strategy"] == "propensity"][0]["qini"])
    ok &= check("S-learner top-20% uplift (pp)",
                metrics.uplift_at_k(y, t, test.tau_s_learner.to_numpy(), 0.2) * 100, 1.5033, 2e-3)
    ok &= check("propensity top-20% uplift (pp)",
                metrics.uplift_at_k(y, t, test.p_response.to_numpy(), 0.2) * 100, 1.1732, 2e-3)

    p = float(t.mean())
    mask = metrics.top_k_mask(test.tau_s_learner.to_numpy(), 0.2)
    ok &= check("S-learner policy value @20% (pp)",
                metrics.policy_value_ipw(y, t, mask, p) * 100, 1.5219, 2e-3)

    ok &= check("avg order value", df.loc[df.spend > 0, "spend"].mean(), 116.3635, 1e-3)
    ok &= check("breakeven conversion rate", policy["assumptions"]["breakeven_incremental_conversion_rate"], 0.002148, 1e-5)
    ok &= check("predictive test PR-AUC", pred["calibrated_selected_model"]["test"]["pr_auc"], 0.015890, 1e-5)
    ok &= check("predictive test ROC-AUC", pred["calibrated_selected_model"]["test"]["roc_auc"], 0.633870, 1e-5)

    print("\nAll claims verified." if ok else "\nSome claims did not verify.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
