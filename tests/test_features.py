"""Feature engineering and split integrity tests."""
import numpy as np
import pandas as pd
import pytest

from marketlift.data.features import FEATURES, OUTCOMES, engineer
from marketlift.models.common import feature_frame


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv("data/raw/hillstrom.csv")


def test_engineer_shapes_and_ids(raw):
    df = engineer(raw)
    assert len(df) == len(raw)
    assert df["customer_id"].is_unique
    assert set(df["arm"]) == {"control", "mens_email", "womens_email"}


def test_treatment_flag_matches_arm(raw):
    df = engineer(raw)
    assert ((df["arm"] != "control").astype(int) == df["treatment"]).all()


def test_no_outcome_leakage_into_features(raw):
    df = engineer(raw)
    for outcome in OUTCOMES:
        assert outcome not in FEATURES
    X = feature_frame(df.head(100))
    assert set(X.columns) == set(FEATURES)
    assert "treatment" not in X.columns


def test_history_segment_order_is_ordinal(raw):
    df = engineer(raw)
    mapping = df.groupby("history_segment")["history_segment_order"].nunique()
    assert (mapping == 1).all()
    assert df["history_segment_order"].between(1, 7).all()


def test_value_tiers_are_quartiles(raw):
    df = engineer(raw)
    counts = df["value_tier"].value_counts()
    assert len(counts) == 4
    assert counts.max() - counts.min() <= 2


def test_splits_are_disjoint_and_complete(raw):
    from marketlift.data.features import assign_splits

    df = assign_splits(engineer(raw), seed=42, train=0.6, val=0.2, test=0.2)
    assert df["split"].isin(["train", "val", "test"]).all()
    assert df["split"].notna().all()
    assert df.groupby("split").size().sum() == len(df)
    shares = df["split"].value_counts(normalize=True)
    assert abs(shares["train"] - 0.6) < 0.01
    assert abs(shares["test"] - 0.2) < 0.01


def test_split_is_deterministic(raw):
    from marketlift.data.features import assign_splits

    a = assign_splits(engineer(raw), seed=42, train=0.6, val=0.2, test=0.2)
    b = assign_splits(engineer(raw), seed=42, train=0.6, val=0.2, test=0.2)
    assert (a["split"].astype(str) == b["split"].astype(str)).all()
    c = assign_splits(engineer(raw), seed=7, train=0.6, val=0.2, test=0.2)
    assert (a["split"].astype(str) != c["split"].astype(str)).any()


def test_treatment_balance_within_splits(raw):
    from marketlift.data.features import assign_splits

    df = assign_splits(engineer(raw), seed=42, train=0.6, val=0.2, test=0.2)
    for split, g in df.groupby("split", observed=True):
        share = (g["arm"] == "control").mean()
        assert abs(share - 1 / 3) < 0.02, split
