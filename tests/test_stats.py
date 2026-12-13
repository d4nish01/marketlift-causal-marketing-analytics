"""Statistical routines: correctness against reference implementations."""
import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.proportion import proportions_ztest

from marketlift.stats import experiment as ex


def test_two_proportion_matches_statsmodels():
    k1, n1, k0, n0 = 267, 21307, 122, 21306
    res = ex.two_proportion_test(k1, n1, k0, n0)
    z, p = proportions_ztest([k1, k0], [n1, n0])
    assert res["z_stat"] == pytest.approx(float(z), rel=1e-9)
    assert res["p_value"] == pytest.approx(float(p), rel=1e-9)
    assert res["ci_low"] < res["abs_diff"] < res["ci_high"]


def test_wilson_interval_brackets_rate():
    lo, hi = ex.proportion_ci(5, 1000)
    assert lo < 0.005 < hi
    assert 0 <= lo < hi <= 1


def test_holm_adjust_orders_and_bounds():
    p = [0.001, 0.02, 0.04, 0.5]
    adj = ex.holm_adjust(p)
    assert all(a >= b - 1e-12 for a, b in zip(adj, p))
    assert all(a <= 1 for a in adj)
    assert adj[0] == pytest.approx(0.004)


def test_power_increases_with_effect_and_sample():
    p0 = 0.0057
    small = ex.required_sample_size(p0, p0 * 1.1)
    large = ex.required_sample_size(p0, p0 * 1.5)
    assert small["n_control"] > large["n_control"]
    assert 0 < ex.achieved_power(p0, p0 * 1.5, 21000, 42000) <= 1


def test_bootstrap_ci_covers_point_estimate():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"treatment": rng.integers(0, 2, 4000)})
    df["conversion"] = (rng.random(4000) < 0.01 + 0.01 * df["treatment"]).astype(int)
    res = ex.bootstrap_diff(df, "conversion", n_boot=500, seed=1)
    assert res["ci_low"] <= res["point"] <= res["ci_high"]
    assert res["boot_se"] > 0


def test_segment_effects_holm_column_present():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "treatment": rng.integers(0, 2, 6000),
        "segment": rng.choice(["a", "b", "c"], 6000),
    })
    df["conversion"] = (rng.random(6000) < 0.01 + 0.005 * df["treatment"]).astype(int)
    out = ex.segment_effect_table(df, "segment")
    assert len(out) == 3
    assert out["p_holm"].between(0, 1).all()
