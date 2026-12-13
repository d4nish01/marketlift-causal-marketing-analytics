"""Feature engineering for the Hillstrom email experiment.

Design rules enforced here:
* only pre-treatment information becomes a feature (no outcome, no post-treatment
  behaviour such as ``visit``);
* every derived column has a documented business meaning;
* the treatment label is kept out of the feature matrix and modelled explicitly,
  which is what makes the causal estimators valid.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ARM_MAP = {
    "Mens E-Mail": "mens_email",
    "Womens E-Mail": "womens_email",
    "No E-Mail": "control",
}

HISTORY_MIDPOINTS = {
    "1) $0 - $100": 50.0,
    "2) $100 - $200": 150.0,
    "3) $200 - $350": 275.0,
    "4) $350 - $500": 425.0,
    "5) $500 - $750": 625.0,
    "6) $750 - $1,000": 875.0,
    "7) $1,000 +": 1000.0,
}

NUMERIC_FEATURES = [
    "recency",
    "history",
    "history_log",
    "history_per_month",
    "history_segment_order",
    "mens",
    "womens",
    "newbie",
    "is_multichannel",
    "both_categories",
]

CATEGORICAL_FEATURES = ["zip_code", "channel", "history_segment"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
OUTCOMES = ["visit", "conversion", "spend"]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add identifiers, treatment labels, derived features and value tiers."""
    out = df.copy()
    out.insert(0, "customer_id", [f"C{i:06d}" for i in range(len(out))])

    out["arm"] = out["segment"].map(ARM_MAP)
    if out["arm"].isna().any():
        bad = out.loc[out["arm"].isna(), "segment"].unique().tolist()
        raise ValueError(f"unmapped treatment arms: {bad}")
    out["treatment"] = (out["arm"] != "control").astype("int8")
    out["arm_label"] = out["segment"]

    # history_segment is an ordered band; keep the order and a representative value.
    out["history_segment_order"] = (
        out["history_segment"].str.extract(r"^(\d)\)", expand=False).astype("int8")
    )
    out["history_segment_midpoint"] = out["history_segment"].map(HISTORY_MIDPOINTS).astype("float32")

    out["history"] = out["history"].astype("float32")
    out["history_log"] = np.log1p(out["history"]).astype("float32")
    # Recency is measured in months since the last purchase, so this is the
    # customer's average historical spend per month of relationship.
    out["history_per_month"] = (out["history"] / out["recency"]).astype("float32")

    out["mens"] = out["mens"].astype("int8")
    out["womens"] = out["womens"].astype("int8")
    out["newbie"] = out["newbie"].astype("int8")
    out["is_multichannel"] = (out["channel"] == "Multichannel").astype("int8")
    out["both_categories"] = ((out["mens"] == 1) & (out["womens"] == 1)).astype("int8")

    out["recency_band"] = pd.cut(
        out["recency"], bins=[0, 3, 6, 9, 12], labels=["0-3m", "4-6m", "7-9m", "10-12m"]
    ).astype(str)

    # Customer-value tier from historical spend. Pre-treatment by construction.
    out["value_tier"] = pd.qcut(
        out["history"].rank(method="first"), 4, labels=["Low", "Mid", "High", "Top"]
    ).astype(str)

    for col in ["visit", "conversion"]:
        out[col] = out[col].astype("int8")
    out["spend"] = out["spend"].astype("float32")

    ordered = [
        "customer_id", "arm", "arm_label", "treatment",
        "recency", "recency_band", "history", "history_log", "history_per_month",
        "history_segment", "history_segment_order", "history_segment_midpoint",
        "mens", "womens", "both_categories", "newbie",
        "zip_code", "channel", "is_multichannel", "value_tier",
        "visit", "conversion", "spend",
    ]
    return out[ordered]


def assign_splits(df: pd.DataFrame, seed: int, train: float, val: float, test: float) -> pd.DataFrame:
    """Deterministic train/validation/test split stratified on arm x conversion.

    Stratifying on the outcome within arm keeps the conversion rate, and therefore
    the statistical power of the test set, stable across splits.
    """
    if not np.isclose(train + val + test, 1.0):
        raise ValueError("split fractions must sum to 1")
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["split"] = ""
    strata = out["arm"].astype(str) + "_" + out["conversion"].astype(str)
    for _, idx in out.groupby(strata).groups.items():
        idx = np.array(idx)
        rng.shuffle(idx)
        n = len(idx)
        n_train = int(round(n * train))
        n_val = int(round(n * val))
        out.loc[idx[:n_train], "split"] = "train"
        out.loc[idx[n_train:n_train + n_val], "split"] = "val"
        out.loc[idx[n_train + n_val:], "split"] = "test"
    out["split"] = out["split"].astype("category")
    return out
