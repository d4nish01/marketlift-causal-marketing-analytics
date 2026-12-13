"""Schema, integrity and randomisation checks for the Hillstrom experiment.

The checks are intentionally explicit: each one maps to a claim the project
makes in its reports, so a failure tells a reader exactly which assumption broke.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

RAW_COLUMNS = [
    "recency", "history_segment", "history", "mens", "womens",
    "zip_code", "newbie", "channel", "segment", "visit", "conversion", "spend",
]

ARM_MAP = {
    "Mens E-Mail": "mens_email",
    "Womens E-Mail": "womens_email",
    "No E-Mail": "control",
}


@dataclass
class ValidationReport:
    checks: List[Dict[str, Any]] = field(default_factory=list)

    def add(self, name: str, passed: bool, detail: str, severity: str = "error") -> None:
        self.checks.append(
            {"check": name, "passed": bool(passed), "detail": detail, "severity": severity}
        )

    @property
    def failed(self) -> List[Dict[str, Any]]:
        return [c for c in self.checks if not c["passed"] and c["severity"] == "error"]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "checks": self.checks,
            "n_checks": len(self.checks),
            "n_failed": len(self.failed),
            "passed": len(self.failed) == 0,
        }


def _smd(x: pd.Series, treat: pd.Series) -> float:
    """Standardised mean difference between treated and control (pooled SD)."""
    a, b = x[treat == 1], x[treat == 0]
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    if pooled == 0:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)


def validate_raw(df: pd.DataFrame) -> ValidationReport:
    """Run every pre-analysis integrity check on the raw dataframe."""
    rep = ValidationReport()

    rep.add(
        "schema.columns",
        list(df.columns) == RAW_COLUMNS,
        f"expected {RAW_COLUMNS}, got {list(df.columns)}",
    )
    rep.add("schema.row_count", len(df) == 64_000, f"{len(df):,} rows (documented: 64,000)")
    rep.add(
        "integrity.missing_values",
        int(df.isna().sum().sum()) == 0,
        f"{int(df.isna().sum().sum())} missing cells across {df.shape[1]} columns",
    )

    # Arm sizes: randomisation should produce near-equal thirds.
    arm_counts = df["segment"].value_counts()
    rep.add(
        "design.arms_present",
        set(arm_counts.index) == set(ARM_MAP),
        f"arms: {arm_counts.to_dict()}",
    )
    imbalance = (arm_counts.max() - arm_counts.min()) / len(df)
    rep.add(
        "design.arm_balance",
        imbalance < 0.01,
        f"max-min arm share difference = {imbalance:.4%} (threshold 1%)",
    )

    # Outcome coding.
    rep.add(
        "outcome.binary_flags",
        set(df["visit"].unique()) <= {0, 1} and set(df["conversion"].unique()) <= {0, 1},
        f"visit={sorted(df['visit'].unique())}, conversion={sorted(df['conversion'].unique())}",
    )
    rep.add(
        "outcome.spend_non_negative",
        bool((df["spend"] >= 0).all()),
        f"min spend = {df['spend'].min():.2f}",
    )
    inconsistent = int(((df["spend"] > 0) & (df["conversion"] == 0)).sum())
    rep.add(
        "outcome.spend_implies_conversion",
        inconsistent == 0,
        f"{inconsistent} rows have spend > 0 without a conversion",
    )
    zero_spend_converters = int(((df["conversion"] == 1) & (df["spend"] == 0)).sum())
    rep.add(
        "outcome.conversion_with_spend",
        zero_spend_converters == 0,
        f"{zero_spend_converters} conversions recorded with zero spend",
        severity="warning",
    )

    # Pre-treatment covariates must not predict assignment.
    treated = (df["segment"] != "No E-Mail").astype(int)
    numeric = ["recency", "history", "mens", "womens", "newbie"]
    worst = 0.0
    details = []
    for col in numeric:
        s = _smd(df[col].astype(float), treated)
        worst = max(worst, abs(s))
        details.append(f"{col}={s:+.4f}")
    rep.add(
        "design.covariate_balance_smd",
        worst < 0.10,
        "standardised mean differences (treated vs control): " + ", ".join(details),
    )

    for col in ["zip_code", "channel"]:
        table = pd.crosstab(df[col], treated)
        chi2, p, _, _ = stats.chi2_contingency(table)
        rep.add(
            f"design.assignment_independent.{col}",
            p > 0.01,
            f"chi-square p={p:.4f}",
        )

    # Duplicate feature vectors are expected: the feature space is coarse
    # (recency x history band x flags x channel x zip) so collisions occur.
    feature_cols = [c for c in RAW_COLUMNS if c not in ("visit", "conversion", "spend")]
    dups = int(df.duplicated(subset=feature_cols).sum())
    rep.add(
        "integrity.duplicate_feature_vectors",
        True,
        f"{dups:,} rows share an identical feature vector; retained because each row is a "
        "distinct customer and no customer identifier exists to deduplicate on",
        severity="info",
    )
    return rep


def validate_processed(df: pd.DataFrame) -> ValidationReport:
    """Post-engineering checks used by the pipeline and the test suite."""
    rep = ValidationReport()
    rep.add("processed.row_count", len(df) == 64_000, f"{len(df):,} rows")
    rep.add(
        "processed.unique_customer_id",
        df["customer_id"].is_unique,
        f"{df['customer_id'].nunique():,} unique ids",
    )
    rep.add(
        "processed.treatment_binary",
        set(df["treatment"].unique()) == {0, 1},
        f"treatment values {sorted(df['treatment'].unique())}",
    )
    rep.add(
        "processed.treatment_matches_arm",
        bool((df["treatment"] == (df["arm"] != "control")).all()),
        "treatment flag consistent with arm label",
    )
    rep.add(
        "processed.history_segment_ordinal",
        df["history_segment_order"].between(1, 7).all(),
        f"range {df['history_segment_order'].min()}-{df['history_segment_order'].max()}",
    )
    return rep
