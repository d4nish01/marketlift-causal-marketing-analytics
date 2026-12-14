"""Uplift metric tests: direction, scale and estimator behaviour."""
import numpy as np
import pandas as pd
import pytest

from marketlift.evaluation import metrics


def _sim(n=30000, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 2, n)
    tau = np.where(rng.random(n) < 0.3, 0.08, 0.0)
    y = (rng.random(n) < 0.02 + tau * t).astype(int)
    oracle = tau + rng.normal(0, 0.004, n)
    return y, t, oracle


def test_qini_orders_oracle_random_and_inverse():
    y, t, oracle = _sim()
    q_oracle = metrics.qini_coefficient(y, t, oracle)
    q_random = metrics.qini_coefficient(y, t, np.random.default_rng(1).normal(size=len(y)))
    q_inverse = metrics.qini_coefficient(y, t, -oracle)
    assert q_oracle > 0
    assert abs(q_random) < q_oracle
    assert q_inverse < 0


def test_qini_curve_endpoints():
    y, t, oracle = _sim(5000)
    curve = metrics.qini_curve(y, t, oracle)
    assert curve["depth"].iloc[-1] == pytest.approx(1.0)
    ate = y[t == 1].mean() - y[t == 0].mean()
    assert curve["qini"].iloc[-1] == pytest.approx(ate, rel=1e-9)


def test_uplift_at_k_monotone_quality():
    y, t, oracle = _sim()
    good = metrics.uplift_at_k(y, t, oracle, 0.2)
    bad = metrics.uplift_at_k(y, t, -oracle, 0.2)
    assert good > bad


def test_policy_value_ipw_recovers_ate_for_everyone():
    y, t, oracle = _sim()
    value = metrics.policy_value_ipw(y, t, np.ones(len(y), dtype=bool), float(t.mean()))
    ate = y[t == 1].mean() - y[t == 0].mean()
    assert value == pytest.approx(ate, rel=0.05)


def test_top_k_mask_selects_by_rank_not_by_position():
    score = np.array([0.1, 0.9, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4, 0.5, 0.0])
    mask = metrics.top_k_mask(score, 0.3)
    assert mask.sum() == 3
    # Highest scores are indices 1, 2 and 4 - not the first three rows.
    assert set(np.flatnonzero(mask)) == {1, 2, 4}


def test_precision_at_k_matches_manual():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    score = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    res = metrics.precision_at_k(y, score, 0.2)
    assert res["n_targeted"] == 2
    assert res["precision"] == pytest.approx(0.5)


def test_classification_metrics_keys():
    y, _, tau = _sim(2000)
    # Classification metrics need a probability, so map the effect scale to [0, 1].
    score = np.clip(0.02 + tau, 0, 1)
    out = metrics.classification_metrics(y, score)
    for key in ["roc_auc", "pr_auc", "precision", "recall", "f1", "log_loss", "brier"]:
        assert key in out


def test_top_k_selection_is_the_same_everywhere_and_counts_rows_selected():
    """Ties must not change who is targeted, and the incremental count must use
    the rows the rule actually selects rather than len(y) * k."""
    n, k = 101, 0.1
    rng = np.random.default_rng(0)
    y = (rng.random(n) < 0.2).astype(int)
    t = rng.integers(0, 2, n)
    score = np.round(rng.random(n), 1)          # heavy ties on purpose

    mask = metrics.top_k_mask(score, k)
    n_targeted = int(mask.sum())
    assert n_targeted == 10                      # round(101 * 0.1) == 10

    assert metrics.precision_at_k(y, score, k)["n_targeted"] == n_targeted
    assert metrics.uplift_at_k(y, t, score, k) == pytest.approx(
        y[mask][t[mask] == 1].mean() - y[mask][t[mask] == 0].mean()
    )
    assert metrics.incremental_conversions_at_k(y, t, score, k) == pytest.approx(
        metrics.uplift_at_k(y, t, score, k) * n_targeted
    )
