"""Shared model plumbing: feature matrices, preprocessors, split helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from marketlift.data.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Model matrix: pre-treatment features only (no outcomes, no treatment)."""
    X = df[FEATURES].copy()
    for c in CATEGORICAL_FEATURES:
        X[c] = X[c].astype(str)
    return X


def make_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    numeric = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def make_pipeline(estimator, scale_numeric: bool = False) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(scale_numeric)), ("model", estimator)])


def split_frames(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {s: df[df["split"] == s].reset_index(drop=True) for s in ["train", "val", "test"]}


def feature_names(pipeline: Pipeline) -> list[str]:
    prep = pipeline.named_steps["prep"]
    names = list(NUMERIC_FEATURES)
    enc = prep.named_transformers_["cat"]
    if hasattr(enc, "get_feature_names_out"):
        names += [n.replace("x0_", "").replace("x1_", "").replace("x2_", "") for n in enc.get_feature_names_out(CATEGORICAL_FEATURES)]
    return names
