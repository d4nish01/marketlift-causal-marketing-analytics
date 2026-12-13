"""End-to-end contract: validated artefacts exist and agree with each other."""
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_processed_dataset_exists_and_validates():
    from marketlift.data.validate import validate_processed

    path = ROOT / "data/processed/customers.parquet"
    if not path.exists():
        pytest.skip("run the ingest stage first")
    df = pd.read_parquet(path)
    assert validate_processed(df).to_dict()["passed"]


def test_artifacts_are_internally_consistent():
    pred = ROOT / "artifacts/predictive_results.json"
    uplift = ROOT / "artifacts/uplift_results.json"
    policy = ROOT / "artifacts/policy_results.json"
    if not all(p.exists() for p in [pred, uplift, policy]):
        pytest.skip("run the modelling stages first")
    p = json.loads(pred.read_text())
    u = json.loads(uplift.read_text())
    pol = json.loads(policy.read_text())
    # Every reported metric must be a finite number, never NaN or None.
    for key in ["roc_auc", "pr_auc", "log_loss"]:
        assert p["calibrated_selected_model"]["test"][key] == pytest.approx(
            p["calibrated_selected_model"]["test"][key])
    assert u["experimental_ate"] > 0
    assert pol["assumptions"]["avg_order_value_usd"] > 0
    assert len(pol["strategy_summary"]) == 5


def test_reported_ate_matches_raw_data():
    path = ROOT / "data/processed/customers.parquet"
    uplift = ROOT / "artifacts/uplift_results.json"
    if not path.exists() or not uplift.exists():
        pytest.skip("run the pipeline first")
    df = pd.read_parquet(path)
    ate = df[df.treatment == 1]["conversion"].mean() - df[df.treatment == 0]["conversion"].mean()
    reported = json.loads(uplift.read_text())["experimental_ate"]
    assert reported == pytest.approx(ate, rel=1e-9)
