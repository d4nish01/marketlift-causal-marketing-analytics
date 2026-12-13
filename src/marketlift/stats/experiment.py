"""Frequentist analysis of the randomised email experiment.

Every function returns plain Python structures so the numbers can be written to
JSON, rendered in reports and asserted in tests without re-deriving them.

Estimand conventions
--------------------
* ``treatment`` = received either email creative; control = no email.
* Primary outcome = ``conversion`` (a purchase in the two-week window).
* Secondary outcomes = ``visit`` and ``spend``.
* Inference is run on the full randomised sample, which is the valid population
  for a designed experiment. The held-out test split is reserved for model
  evaluation so that model metrics are not contaminated by the data used to
  choose models.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps
from statsmodels.stats.proportion import proportion_confint, proportions_ztest


# --------------------------------------------------------------------------- #
# Proportions
# --------------------------------------------------------------------------- #
def proportion_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a single proportion (stable at low rates)."""
    lo, hi = proportion_confint(k, n, alpha=alpha, method="wilson")
    return float(lo), float(hi)


def newcombe_diff_ci(k1: int, n1: int, k0: int, n0: int, alpha: float = 0.05) -> tuple[float, float]:
    """Newcombe hybrid-score interval for a difference of two proportions."""
    p1, p0 = k1 / n1, k0 / n0
    l1, u1 = proportion_ci(k1, n1, alpha)
    l0, u0 = proportion_ci(k0, n0, alpha)
    d = p1 - p0
    lo = d - np.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2)
    hi = d + np.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)
    return float(lo), float(hi)


def two_proportion_test(k1: int, n1: int, k0: int, n0: int) -> Dict[str, float]:
    """Two-sided two-proportion z-test with a Newcombe confidence interval."""
    z, p = proportions_ztest([k1, k0], [n1, n0], alternative="two-sided")
    p1, p0 = k1 / n1, k0 / n0
    lo, hi = newcombe_diff_ci(k1, n1, k0, n0)
    return {
        "rate_treated": p1,
        "rate_control": p0,
        "abs_diff": p1 - p0,
        "rel_lift": (p1 / p0 - 1.0) if p0 > 0 else np.nan,
        "ci_low": lo,
        "ci_high": hi,
        "z_stat": float(z),
        "p_value": float(p),
        "n_treated": int(n1),
        "n_control": int(n0),
        "k_treated": int(k1),
        "k_control": int(k0),
    }


def wilson_from_counts(k: int, n: int) -> Dict[str, float]:
    lo, hi = proportion_ci(k, n)
    return {"rate": k / n, "ci_low": lo, "ci_high": hi, "n": int(n), "k": int(k)}


# --------------------------------------------------------------------------- #
# Continuous outcomes
# --------------------------------------------------------------------------- #
def welch_mean_test(y1: Sequence[float], y0: Sequence[float]) -> Dict[str, float]:
    """Welch t-test for a difference in means, with a normal-approximation CI."""
    y1 = np.asarray(y1, dtype=float)
    y0 = np.asarray(y0, dtype=float)
    diff = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    dof = (y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0)) ** 2 / (
        (y1.var(ddof=1) / len(y1)) ** 2 / (len(y1) - 1)
        + (y0.var(ddof=1) / len(y0)) ** 2 / (len(y0) - 1)
    )
    t = diff / se if se > 0 else 0.0
    p = 2 * sps.t.sf(abs(t), dof)
    crit = sps.t.ppf(0.975, dof)
    return {
        "mean_treated": float(y1.mean()),
        "mean_control": float(y0.mean()),
        "abs_diff": float(diff),
        "ci_low": float(diff - crit * se),
        "ci_high": float(diff + crit * se),
        "t_stat": float(t),
        "p_value": float(p),
        "n_treated": int(len(y1)),
        "n_control": int(len(y0)),
    }


def bootstrap_diff(
    df: pd.DataFrame,
    outcome: str,
    treat_col: str = "treatment",
    n_boot: int = 5_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Stratified bootstrap of the difference in means.

    Resampling is done within arm, so each replicate keeps the original arm
    sizes and the treated/control comparison stays like-for-like.
    """
    rng = np.random.default_rng(seed)
    y = df[outcome].to_numpy(dtype=float)
    t = df[treat_col].to_numpy(dtype=int)
    y1, y0 = y[t == 1], y[t == 0]
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        s1 = y1[rng.integers(0, len(y1), len(y1))]
        s0 = y0[rng.integers(0, len(y0), len(y0))]
        diffs[b] = s1.mean() - s0.mean()
    return {
        "point": float(y1.mean() - y0.mean()),
        "boot_mean": float(diffs.mean()),
        "boot_se": float(diffs.std(ddof=1)),
        "ci_low": float(np.quantile(diffs, alpha / 2)),
        "ci_high": float(np.quantile(diffs, 1 - alpha / 2)),
        "n_boot": int(n_boot),
    }


# --------------------------------------------------------------------------- #
# Power
# --------------------------------------------------------------------------- #
def required_sample_size(
    p_control: float, p_treated: float, alpha: float = 0.05, power: float = 0.8, ratio: float = 1.0
) -> Dict[str, float]:
    """Per-arm sample size for a two-proportion test (normal approximation)."""
    z_a = sps.norm.ppf(1 - alpha / 2)
    z_b = sps.norm.ppf(power)
    p_bar = (p_control + ratio * p_treated) / (1 + ratio)
    num = (z_a * np.sqrt((1 + 1 / ratio) * p_bar * (1 - p_bar))
           + z_b * np.sqrt(p_control * (1 - p_control) + p_treated * (1 - p_treated) / ratio)) ** 2
    n_control = num / (p_treated - p_control) ** 2
    return {
        "n_control": float(np.ceil(n_control)),
        "n_treated": float(np.ceil(n_control * ratio)),
        "p_control": p_control,
        "p_treated": p_treated,
        "alpha": alpha,
        "power": power,
    }


def achieved_power(
    p_control: float, p_treated: float, n_control: int, n_treated: int, alpha: float = 0.05
) -> float:
    """Power of the two-proportion z-test at the observed arm sizes."""
    se = np.sqrt(p_control * (1 - p_control) / n_control + p_treated * (1 - p_treated) / n_treated)
    if se == 0:
        return float("nan")
    z_a = sps.norm.ppf(1 - alpha / 2)
    delta = abs(p_treated - p_control)
    return float(sps.norm.cdf((delta - z_a * se) / se) + sps.norm.cdf((-delta - z_a * se) / se))


def minimum_detectable_effect(
    p_control: float, n_control: int, n_treated: int, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest absolute lift detectable at the given power and arm sizes."""
    z_a = sps.norm.ppf(1 - alpha / 2)
    z_b = sps.norm.ppf(power)
    se0 = np.sqrt(p_control * (1 - p_control) / n_control + p_control * (1 - p_control) / n_treated)
    return float((z_a + z_b) * se0)


def holm_adjust(p_values: Iterable[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(list(p_values), dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


# --------------------------------------------------------------------------- #
# Balance and treatment-effect tables
# --------------------------------------------------------------------------- #
def balance_table(df: pd.DataFrame, columns: Iterable[str], treat_col: str = "treatment") -> pd.DataFrame:
    """Standardised mean differences and variance ratios, treated vs control."""
    rows = []
    t = df[treat_col] == 1
    for col in columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            a, b = df.loc[t, col].astype(float), df.loc[~t, col].astype(float)
            pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
            smd = (a.mean() - b.mean()) / pooled if pooled else 0.0
            vr = a.var(ddof=1) / b.var(ddof=1) if b.var(ddof=1) else np.nan
            rows.append({"variable": col, "mean_treated": a.mean(), "mean_control": b.mean(),
                         "smd": smd, "variance_ratio": vr, "type": "numeric"})
        else:
            # For categoricals, report the largest single-level SMD.
            worst, level = 0.0, None
            for lvl in df[col].dropna().unique():
                a = (df.loc[t, col] == lvl).astype(float)
                b = (df.loc[~t, col] == lvl).astype(float)
                pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
                smd = (a.mean() - b.mean()) / pooled if pooled else 0.0
                if abs(smd) > abs(worst):
                    worst, level = smd, lvl
            rows.append({"variable": col, "mean_treated": np.nan, "mean_control": np.nan,
                         "smd": worst, "variance_ratio": np.nan,
                         "type": f"categorical (worst level: {level})"})
    out = pd.DataFrame(rows)
    out["abs_smd"] = out["smd"].abs()
    return out.sort_values("abs_smd", ascending=False).reset_index(drop=True)


def arm_effect_table(df: pd.DataFrame, outcomes: Sequence[str] = ("visit", "conversion", "spend")) -> pd.DataFrame:
    """Each non-control arm vs control, for every outcome."""
    rows = []
    control = df[df["arm"] == "control"]
    for arm in [a for a in df["arm"].unique() if a != "control"]:
        treated = df[df["arm"] == arm]
        for outcome in outcomes:
            if outcome in ("visit", "conversion"):
                res = two_proportion_test(
                    int(treated[outcome].sum()), len(treated),
                    int(control[outcome].sum()), len(control),
                )
                rows.append({"arm": arm, "outcome": outcome, **res})
            else:
                res = welch_mean_test(treated[outcome], control[outcome])
                rows.append({"arm": arm, "outcome": outcome, **res,
                             "rate_treated": np.nan, "rate_control": np.nan,
                             "rel_lift": np.nan})
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for outcome in outcomes:
        mask = out["outcome"] == outcome
        out.loc[mask, "p_holm"] = holm_adjust(out.loc[mask, "p_value"])
    return out


def segment_effect_table(
    df: pd.DataFrame, by: str, outcome: str = "conversion", treat_col: str = "treatment"
) -> pd.DataFrame:
    """Difference in outcome rate by segment, with Holm correction across segments."""
    rows = []
    for level, g in df.groupby(by):
        t = g[g[treat_col] == 1]
        c = g[g[treat_col] == 0]
        if len(t) == 0 or len(c) == 0:
            continue
        res = two_proportion_test(
            int(t[outcome].sum()), len(t), int(c[outcome].sum()), len(c)
        )
        rows.append({"segment": str(level), "n": len(g), **res})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm_adjust(out["p_value"])
        out["significant_holm"] = out["p_holm"] < 0.05
    return out
