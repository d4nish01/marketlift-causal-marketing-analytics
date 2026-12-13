"""Render the project architecture diagram from code so it never goes stale."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

LAYERS = [
    ("Source", ["Hillstrom CSV\n64,000 customers\n3 randomised arms"], "#DDEBF7"),
    ("Ingestion\n& validation", ["Checksum verify", "Schema checks", "Balance checks",
                                 "Feature engineering", "Parquet + DuckDB"], "#BDD7EE"),
    ("Analytics", ["SQL layer\n(window functions,\nCTEs, segmentation)",
                   "EDA\n(figures, tables)", "Experimentation\n(tests, CIs, power)"], "#9DC3E6"),
    ("Modelling", ["Response models\n(LR, RF, LGBM, XGB)", "Causal models\n(S, T, X, DR, forest)",
                   "Evaluation\n(Qini, AUUC, uplift@k)"], "#8EAADB"),
    ("Decision", ["Policy value (IPW)", "Budget optimisation", "Sensitivity analysis"], "#B4C7E7"),
    ("Delivery", ["Streamlit dashboard", "Excel workbook", "Reports & interview pack"], "#FBE5D6"),
]


def build() -> Path:
    fig, ax = plt.subplots(figsize=(12.5, 6.6))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(-0.55, 6.6)
    ax.axis("off")

    y = 6.0
    height = 0.82
    for title, boxes, color in LAYERS:
        ax.add_patch(mpatches.FancyBboxPatch((0.15, y - height), 2.05, height,
                                             boxstyle="round,pad=0.02", fc=color, ec="#7F7F7F"))
        ax.text(1.17, y - height / 2, title, ha="center", va="center", fontsize=9.5, fontweight="bold")
        n = len(boxes)
        width = (12.5 - 2.6) / n
        for i, b in enumerate(boxes):
            x = 2.4 + i * width
            ax.add_patch(mpatches.FancyBboxPatch((x + 0.05, y - height + 0.06), width - 0.14,
                                                 height - 0.12, boxstyle="round,pad=0.02",
                                                 fc="white", ec="#7F7F7F", lw=0.8))
            ax.text(x + width / 2, y - height / 2, b, ha="center", va="center", fontsize=8.2)
        if y - height > 0.7:
            ax.annotate("", xy=(1.17, y - height - 0.02), xytext=(1.17, y - height - 0.30),
                        arrowprops=dict(arrowstyle="-|>", color="#404040", lw=1.1))
        y -= 1.02

    ax.text(6.2, 6.45, "MarketLift architecture: one reproducible pipeline, artefacts as the contract",
            ha="center", fontsize=12, fontweight="bold")
    ax.text(6.2, -0.42,
            "Every downstream layer reads files written by the layer above (Parquet, DuckDB, JSON, CSV). "
            "No number is typed by hand.",
            ha="center", fontsize=8.5, style="italic", color="#404040")

    out = ROOT / "reports" / "figures" / "00_architecture.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white", dpi=150)
    plt.close(fig)
    print(out)
    return out


if __name__ == "__main__":
    build()
