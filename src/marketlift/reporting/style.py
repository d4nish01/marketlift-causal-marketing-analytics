"""Shared plotting style so every figure in the repository looks consistent."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = {
    "control": "#8C8C8C",
    "mens_email": "#1F4E79",
    "womens_email": "#C55A11",
    "accent": "#2E75B6",
    "highlight": "#C00000",
    "neutral": "#D9D9D9",
    "ink": "#262626",
}

ARM_LABELS = {
    "control": "No e-mail (control)",
    "mens_email": "Men's e-mail",
    "womens_email": "Women's e-mail",
}


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 140,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#BFBFBF",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E6E6E6",
            "grid.linewidth": 0.8,
            "legend.frameon": False,
            "figure.autolayout": False,
        }
    )


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
