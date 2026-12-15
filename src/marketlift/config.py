"""Configuration loading for MarketLift.

All tunable parameters live in ``config/config.yaml`` so that every number used
in the analysis can be traced to one file in the repository.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DataConfig:
    source_url: str
    raw_path: str
    raw_md5: str
    parquet_path: str
    db_path: str


@dataclass
class SplitConfig:
    seed: int = 42
    train_frac: float = 0.6
    val_frac: float = 0.2
    test_frac: float = 0.2


@dataclass
class ModelingConfig:
    seed: int = 42
    n_splits: int = 3
    optuna_trials: int = 14
    optuna_timeout_seconds: int = 200


@dataclass
class BusinessConfig:
    email_cost_usd: float = 0.10
    gross_margin_rate: float = 0.40
    baseline_email_cost_usd: float = 0.10
    sensitivity: Dict[str, List[float]] = field(default_factory=dict)


@dataclass
class Paths:
    artifacts_dir: str = "artifacts"
    figures_dir: str = "reports/figures"
    tables_dir: str = "reports/tables"

    def resolve(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else REPO_ROOT / path


@dataclass
class Settings:
    data: DataConfig
    split: SplitConfig
    modeling: ModelingConfig
    business: BusinessConfig
    paths: Paths

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Settings":
        cfg_path = Path(path) if path else REPO_ROOT / "config" / "config.yaml"
        raw: Dict[str, Any] = yaml.safe_load(cfg_path.read_text())
        return cls(
            data=DataConfig(**raw["data"]),
            split=SplitConfig(**raw["split"]),
            modeling=ModelingConfig(**raw["modeling"]),
            business=BusinessConfig(**raw["business"]),
            paths=Paths(**raw["paths"]),
        )

    def path(self, key: str) -> Path:
        """Resolve a path from the data or paths block to an absolute path."""
        for block in (self.paths, self.data):
            if hasattr(block, key):
                return self.paths.resolve(getattr(block, key))
        raise KeyError(key)

# Defaults mirror config/config.yaml so a missing key cannot change the run silently.
