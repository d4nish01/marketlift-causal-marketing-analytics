"""Evaluation metrics for response models and uplift models.

Definitions are stated explicitly because uplift metrics are frequently
mis-reported in portfolio projects:

Qini curve
    Customers sorted by predicted incremental effect, highest first. At each
    depth k, the curve value is
        gain(k) = [conversions_treated(k)/N_treated_total]
                - [conversions_control(k)/N_control_total]
    so a random ranking produces the straight line from (0, 0) to (1, ATE).
Qini coefficient
    Area between the model curve and that random line, in conversions per
    customer. Positive means the ranking concentrates incremental conversions
    above chance; 0 means no better than random targeting.
AUUC
    Same curve expressed as raw incremental conversions per 1,000 customers
    targeted. Useful for budgeting because it is not normalised away.
Uplift@k
    Incremental conversion rate among the top k% of customers, estimated with
    the same difference-of-rates formula restricted to the top-k slice.
Policy value (IPW)
    Unbiased estimate of the incremental conversion rate a targeting rule would
    produce, using the known randomisation probability:
        mean_over_targeted[ 1{t=1} y / e  -  1{t=0} y / (1-e) ]
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #
def classification_metrics(y_true: Sequence[int], y_score: Sequence[float],
                           threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "log_loss": float(log_loss(y_true, np.clip(y_score, 1e-9, 1 - 1e-9))),
        "brier": float(brier_score_loss(y_true, y_score)),
        "base_rate": float(y_true.mean()),
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
    }


def precision_at_k(y_true: Sequence[int], y_score: Sequence[float], k: float) -> Dict[str, float]:
    """Precision (and lift over base rate) in the top-k fraction by score."""
    y_true = np.asarray(y_true)
    mask = top_k_mask(y_score, k)
    n = int(mask.sum())
    precision = float(y_true[mask].mean())
    base = float(y_true.mean())
    return {"k": k, "n_targeted": n, "precision": precision, "base_rate": base,
            "lift": precision / base if base else float("nan")}


def calibration_table(y_true: Sequence[int], y_score: Sequence[float], n_bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_score)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    out = (
        df.groupby("bin")
        .agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
        .reset_index()
    )
    out["gap"] = out["predicted"] - out["observed"]
    return out


def expected_calibration_error(y_true: Sequence[int], y_score: Sequence[float], n_bins: int = 10) -> float:
    tab = calibration_table(y_true, y_score, n_bins)
    weights = tab["n"] / tab["n"].sum()
    return float((weights * tab["gap"].abs()).sum())


# --------------------------------------------------------------------------- #
# Uplift curves
# --------------------------------------------------------------------------- #
def qini_curve(y: Sequence[int], t: Sequence[int], score: Sequence[float]) -> pd.DataFrame:
    """Return depth, qini gain and raw incremental conversions along the ranking."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=int)
    score = np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="mergesort")
    y, t = y[order], t[order]
    n = len(y)
    n_t_total = t.sum()
    n_c_total = (1 - t).sum()
    if n_t_total == 0 or n_c_total == 0:
        raise ValueError("both arms are required to compute an uplift curve")

    cum_t = np.cumsum(y * t)
    cum_c = np.cumsum(y * (1 - t))
    cum_nt = np.cumsum(t)
    cum_nc = np.cumsum(1 - t)

    qini = cum_t / n_t_total - cum_c / n_c_total
    # Incremental conversions in the top-k, rescaling control volume to the
    # treated volume inside the slice so the two are comparable.
    scaled_control = np.where(cum_nc > 0, cum_c * (cum_nt / np.maximum(cum_nc, 1)), 0.0)
    incremental = cum_t - scaled_control
    return pd.DataFrame(
        {
            "depth": np.arange(1, n + 1) / n,
            "qini": qini,
            "incremental_conversions": incremental,
            "incremental_per_1000": incremental / n * 1000,
        }
    )


def qini_coefficient(y, t, score) -> float:
    """Area between the qini curve and the random-targeting line (conversions/customer)."""
    curve = qini_curve(y, t, score)
    x = curve["depth"].to_numpy()
    yv = curve["qini"].to_numpy()
    ate = yv[-1]
    random_line = x * ate
    return float(np.trapezoid(yv - random_line, x))


def auuc(y, t, score) -> float:
    """Area under the uplift curve, in incremental conversions per 1,000 customers."""
    curve = qini_curve(y, t, score)
    return float(np.trapezoid(curve["incremental_per_1000"].to_numpy(), curve["depth"].to_numpy()))


def uplift_at_k(y, t, score, k: float) -> float:
    """Incremental conversion rate among the top-k fraction (difference of rates)."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=int)
    mask = top_k_mask(score, k)
    yk, tk = y[mask], t[mask]
    nt, nc = tk.sum(), (1 - tk).sum()
    if nt == 0 or nc == 0:
        return float("nan")
    return float(yk[tk == 1].mean() - yk[tk == 0].mean())


def incremental_conversions_at_k(y, t, score, k: float, population: int | None = None) -> float:
    """Incremental conversions produced by targeting the top-k fraction.

    The count uses the number of rows the top-k rule actually selects, not
    ``len(y) * k``: those differ whenever the rounding in ``top_k_mask`` bites,
    and the two must not disagree about who is targeted.
    """
    rate = uplift_at_k(y, t, score, k)
    n_targeted = int(top_k_mask(score, k).sum())
    total = population if population is not None else len(y)
    return float(rate * total * n_targeted / len(y))


def top_k_mask(score: Sequence[float], k: float) -> np.ndarray:
    """Boolean mask of the top-k fraction of customers by score.

    Built explicitly rather than with an index comparison, because comparing
    ``argsort(score) < n`` selects rows by position value instead of by rank -
    a mistake that silently targets the first n rows regardless of score.
    """
    score = np.asarray(score, dtype=float)
    n = max(int(round(len(score) * k)), 1)
    mask = np.zeros(len(score), dtype=bool)
    mask[np.argsort(-score, kind="mergesort")[:n]] = True
    return mask


def policy_value_ipw(y, t, targeted: np.ndarray, p_treat: float) -> float:
    """IPW estimate of the incremental conversion rate for a targeting rule."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=int)
    targeted = np.asarray(targeted, dtype=bool)
    if targeted.sum() == 0:
        return 0.0
    contrib = np.where(t == 1, y / p_treat, -y / (1 - p_treat))
    return float(contrib[targeted].mean())


def policy_value_dm(tau_hat: np.ndarray, targeted: np.ndarray) -> float:
    """Direct-method (model-based) policy value: mean predicted effect among targeted."""
    tau_hat = np.asarray(tau_hat, dtype=float)
    targeted = np.asarray(targeted, dtype=bool)
    return float(tau_hat[targeted].mean()) if targeted.sum() else 0.0


def bootstrap_curves(
    y, t, scores: Dict[str, np.ndarray], metric: Callable, n_boot: int = 300, seed: int = 42, **kwargs
) -> Dict[str, Dict[str, float]]:
    """Bootstrap each model's metric and the paired gap against the first model.

    Rows are resampled within the evaluation set; the same resample is used for
    every model, so the comparison between models is paired.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    t = np.asarray(t)
    names = list(scores)
    values = {n: [] for n in names}
    n_rows = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n_rows, n_rows)
        yb, tb = y[idx], t[idx]
        if tb.sum() == 0 or (1 - tb).sum() == 0:
            continue
        for name in names:
            values[name].append(metric(yb, tb, np.asarray(scores[name])[idx], **kwargs))
    out = {}
    base = names[0]
    for name in names:
        arr = np.array(values[name])
        out[name] = {
            "point": float(metric(y, t, np.asarray(scores[name]), **kwargs)),
            "ci_low": float(np.quantile(arr, 0.025)),
            "ci_high": float(np.quantile(arr, 0.975)),
            "boot_se": float(arr.std(ddof=1)),
            "n_boot": int(len(arr)),
        }
        if name != base:
            diff = arr - np.array(values[base])
            out[name]["diff_vs_" + base] = float(
                metric(y, t, np.asarray(scores[name]), **kwargs)
                - metric(y, t, np.asarray(scores[base]), **kwargs)
            )
            out[name]["diff_ci_low"] = float(np.quantile(diff, 0.025))
            out[name]["diff_ci_high"] = float(np.quantile(diff, 0.975))
            out[name]["diff_p_two_sided"] = float(2 * min((diff <= 0).mean(), (diff >= 0).mean()))
    return out
