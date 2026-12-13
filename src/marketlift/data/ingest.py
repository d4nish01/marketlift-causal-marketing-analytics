"""Reproducible ingestion: fetch, verify, clean, engineer and persist the data."""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd

from marketlift.config import Settings
from marketlift.data import features, validate


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_raw(settings: Settings) -> Path:
    """Download the raw CSV if absent, then verify its checksum."""
    path = settings.paths.resolve(settings.data.raw_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(settings.data.source_url, timeout=120) as resp:
            path.write_bytes(resp.read())
    digest = md5(path)
    if digest != settings.data.raw_md5:
        raise RuntimeError(f"checksum mismatch for {path}: {digest} != {settings.data.raw_md5}")
    return path


def build_processed(settings: Settings) -> tuple[pd.DataFrame, dict]:
    """Run validation and feature engineering, persist Parquet, return the frame."""
    raw_path = ensure_raw(settings)
    raw = pd.read_csv(raw_path)
    report = validate.validate_raw(raw)
    if not report.to_dict()["passed"]:
        raise RuntimeError(f"raw validation failed: {json.dumps(report.to_dict(), indent=2)}")

    df = features.engineer(raw)
    df = features.assign_splits(
        df,
        seed=settings.split.seed,
        train=settings.split.train_frac,
        val=settings.split.val_frac,
        test=settings.split.test_frac,
    )
    processed_report = validate.validate_processed(df)
    if not processed_report.to_dict()["passed"]:
        raise RuntimeError(f"processed validation failed: {processed_report.to_dict()}")

    out_path = settings.paths.resolve(settings.data.parquet_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    artifacts = settings.paths.resolve(settings.paths.artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    summary = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "raw_md5": md5(raw_path),
        "source_url": settings.data.source_url,
        "validation_raw": report.to_dict(),
        "validation_processed": processed_report.to_dict(),
        "arm_counts": df["arm"].value_counts().to_dict(),
        "split_counts": df["split"].value_counts().to_dict(),
        "conversions": int(df["conversion"].sum()),
        "visits": int(df["visit"].sum()),
        "spend_total": float(df["spend"].sum()),
    }
    (artifacts / "data_quality_report.json").write_text(json.dumps(summary, indent=2))
    return df, summary


def load_processed(settings: Settings) -> pd.DataFrame:
    path = settings.paths.resolve(settings.data.parquet_path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run the ingest stage first")
    return pd.read_parquet(path)
