"""Exploratory analysis: tables and figures that answer business questions.

Each figure is written to ``reports/figures`` and each table to
``reports/tables``; the same tables feed the dashboard and the Excel workbook,
so no number is computed twice in two different ways.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from marketlift.config import Settings
from marketlift.reporting import style


def _ci(p: pd.Series, n: pd.Series) -> pd.Series:
    return 1.96 * np.sqrt(p * (1 - p) / n)


def run(df: pd.DataFrame, settings: Settings) -> dict:
    style.set_style()
    fig_dir = settings.paths.resolve(settings.paths.figures_dir)
    tab_dir = settings.paths.resolve(settings.paths.tables_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    out: dict = {"figures": [], "tables": []}

    def _save_fig(f, name):
        out["figures"].append(str(style.save(f, fig_dir / name)))

    def _save_tab(t, name):
        path = tab_dir / name
        t.to_csv(path, index=False)
        out["tables"].append(str(path))

    # ------------------------------------------------------------------ #
    # 1. Customer base profile
    # ------------------------------------------------------------------ #
    profile = pd.DataFrame(
        {
            "customers": df.groupby("arm").size(),
            "avg_history": df.groupby("arm")["history"].mean(),
            "median_history": df.groupby("arm")["history"].median(),
            "avg_recency_months": df.groupby("arm")["recency"].mean(),
            "share_newbie": df.groupby("arm")["newbie"].mean(),
            "share_multichannel": df.groupby("arm")["is_multichannel"].mean(),
            "share_mens_buyer": df.groupby("arm")["mens"].mean(),
            "share_womens_buyer": df.groupby("arm")["womens"].mean(),
        }
    ).round(4)
    _save_tab(profile.reset_index(), "01_arm_profile.csv")

    value_profile = (
        df.groupby("value_tier")
        .agg(
            customers=("customer_id", "size"),
            avg_history=("history", "mean"),
            total_history=("history", "sum"),
            avg_recency=("recency", "mean"),
            share_newbie=("newbie", "mean"),
            conversion_rate=("conversion", "mean"),
        )
        .assign(customer_share=lambda x: x.customers / x.customers.sum(),
                value_share=lambda x: x.total_history / x.total_history.sum())
        .round(4)
        .reset_index()
    )
    _save_tab(value_profile, "02_value_tier_profile.csv")

    # Pareto: share of historical value held by the top X% of customers.
    h = df["history"].sort_values(ascending=False).to_numpy()
    cum = np.cumsum(h) / h.sum()
    pareto = pd.DataFrame(
        {
            "top_pct_customers": [0.01, 0.05, 0.10, 0.20, 0.50],
        }
    )
    pareto["value_share"] = [
        float(cum[max(int(p * len(h)) - 1, 0)]) for p in pareto["top_pct_customers"]
    ]
    pareto["value_share"] = pareto["value_share"].round(4)
    _save_tab(pareto, "03_revenue_concentration.csv")

    # ------------------------------------------------------------------ #
    # 2. Campaign outcomes by arm
    # ------------------------------------------------------------------ #
    arm = (
        df.groupby("arm")
        .agg(
            customers=("customer_id", "size"),
            visits=("visit", "sum"),
            conversions=("conversion", "sum"),
            revenue=("spend", "sum"),
            visit_rate=("visit", "mean"),
            conversion_rate=("conversion", "mean"),
            revenue_per_customer=("spend", "mean"),
            revenue_per_converter=("spend", lambda s: s[s > 0].mean()),
        )
        .reset_index()
    )
    arm["conv_ci"] = _ci(arm["conversion_rate"], arm["customers"])
    arm = arm.round(5)
    _save_tab(arm, "04_arm_outcomes.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    order = ["control", "womens_email", "mens_email"]
    labels = [style.ARM_LABELS[a] for a in order]
    colors = [style.PALETTE[a] for a in order]
    for ax, metric, title, fmt in zip(
        axes,
        ["visit_rate", "conversion_rate", "revenue_per_customer"],
        ["Visit rate (two weeks)", "Conversion rate (two weeks)", "Revenue per customer"],
        ["{:.1%}", "{:.2%}", "${:.2f}"],
    ):
        vals = arm.set_index("arm").loc[order, metric]
        bars = ax.bar(labels, vals.values, color=colors, width=0.62)
        if metric == "conversion_rate":
            err = arm.set_index("arm").loc[order, "conv_ci"]
            ax.errorbar(labels, vals.values, yerr=err.values, fmt="none",
                        ecolor=style.PALETTE["ink"], capsize=4, lw=1)
        for b, v in zip(bars, vals.values):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v),
                    ha="center", va="bottom", fontsize=9)
        ax.set_title(title)
        if metric != "revenue_per_customer":
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
        ax.set_ylim(0, vals.max() * 1.22)
        ax.tick_params(axis="x", rotation=12)
    fig.suptitle("Randomised e-mail experiment: outcomes by arm (all 64,000 customers)",
                 fontsize=12, fontweight="bold")
    _save_fig(fig, "01_arm_outcomes.png")

    # ------------------------------------------------------------------ #
    # 3. Historical value and spend distributions
    # ------------------------------------------------------------------ #
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].hist(df["history"], bins=60, color=style.PALETTE["accent"], edgecolor="white")
    axes[0].set_title("12-month historical spend per customer")
    axes[0].set_xlabel("Historical spend (USD)")
    axes[0].set_ylabel("Customers")
    axes[0].axvline(df["history"].median(), color=style.PALETTE["highlight"], ls="--", lw=1.2,
                    label=f"median ${df['history'].median():.0f}")
    axes[0].legend()

    spend_pos = df.loc[df["spend"] > 0, "spend"]
    axes[1].hist(spend_pos, bins=40, color=style.PALETTE["womens_email"], edgecolor="white")
    axes[1].set_title(f"Campaign-window spend, converters only (n={len(spend_pos)})")
    axes[1].set_xlabel("Spend in two-week window (USD)")
    axes[1].set_ylabel("Customers")
    axes[1].axvline(spend_pos.mean(), color=style.PALETTE["highlight"], ls="--", lw=1.2,
                    label=f"mean ${spend_pos.mean():.0f}")
    axes[1].legend()
    _save_fig(fig, "02_value_distributions.png")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(pareto["top_pct_customers"], pareto["value_share"], marker="o",
            color=style.PALETTE["accent"], lw=2)
    ax.plot([0, 1], [0, 1], ls="--", color=style.PALETTE["control"], lw=1, label="Perfect equality")
    for x, y in zip(pareto["top_pct_customers"], pareto["value_share"]):
        ax.annotate(f"{y:.0%}", (x, y), textcoords="offset points", xytext=(4, -12), fontsize=9)
    ax.set_xlabel("Share of customers, ranked by historical spend")
    ax.set_ylabel("Cumulative share of historical value")
    ax.set_title("Revenue concentration: the top 20% of customers hold most historical value")
    ax.legend()
    _save_fig(fig, "03_revenue_concentration.png")

    # ------------------------------------------------------------------ #
    # 4. Response by customer segment
    # ------------------------------------------------------------------ #
    tier = (
        df.groupby(["value_tier", "arm"])
        .agg(n=("customer_id", "size"), conv=("conversion", "mean"), visit=("visit", "mean"),
             rev=("spend", "mean"))
        .reset_index()
    )
    tier["conv_ci"] = _ci(tier["conv"], tier["n"])
    _save_tab(tier.round(5), "05_response_by_value_tier.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    tiers = ["Low", "Mid", "High", "Top"]
    width = 0.26
    for ax, metric, title, ylab in zip(
        axes,
        ["conv", "rev"],
        ["Conversion rate by value tier", "Revenue per customer by value tier"],
        ["Conversion rate", "Revenue per customer (USD)"],
    ):
        for i, arm_name in enumerate(order):
            vals = (
                tier[tier.arm == arm_name].set_index("value_tier").reindex(tiers)[metric].values
            )
            x = np.arange(len(tiers)) + (i - 1) * width
            ax.bar(x, vals, width=width, label=style.ARM_LABELS[arm_name],
                   color=style.PALETTE[arm_name])
        ax.set_xticks(np.arange(len(tiers)))
        ax.set_xticklabels(tiers)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.set_xlabel("Historical-value tier (quartile)")
    axes[0].legend(fontsize=8.5)
    _save_fig(fig, "04_response_by_value_tier.png")

    # Heatmap of the men's-email effect across value tier x recency band.
    cell = (
        df[df.arm.isin(["control", "mens_email"])]
        .groupby(["value_tier", "recency_band", "arm"])["conversion"]
        .mean()
        .unstack("arm")
    )
    cell["effect_pp"] = (cell["mens_email"] - cell["control"]) * 100
    pivot = cell["effect_pp"].unstack("recency_band").reindex(
        index=tiers, columns=["0-3m", "4-6m", "7-9m", "10-12m"]
    )
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="Blues", ax=ax,
                cbar_kws={"label": "Percentage-point lift vs control"})
    ax.set_title("Men's e-mail: conversion lift by value tier and recency")
    ax.set_xlabel("Recency band (months since last purchase)")
    ax.set_ylabel("Value tier")
    _save_fig(fig, "05_lift_heatmap.png")

    # Category affinity: did the creative match the customer's past purchases?
    affinity = df.copy()
    affinity["affinity"] = np.select(
        [affinity["mens"].eq(1) & affinity["womens"].eq(0),
         affinity["womens"].eq(1) & affinity["mens"].eq(0),
         affinity["mens"].eq(1) & affinity["womens"].eq(1)],
        ["Men's only", "Women's only", "Both categories"], default="Neither")
    aff = (
        affinity.groupby(["affinity", "arm"])
        .agg(n=("customer_id", "size"), conv=("conversion", "mean"))
        .reset_index()
    )
    _save_tab(aff.round(5), "06_category_affinity.csv")
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    sns.barplot(data=aff, x="affinity", y="conv", hue="arm", order=[
        "Men's only", "Women's only", "Both categories", "Neither"],
        hue_order=order, palette=[style.PALETTE[a] for a in order], ax=ax)
    ax.set_title("Conversion rate by past category affinity and e-mail creative")
    ax.set_ylabel("Conversion rate")
    ax.set_xlabel("Past purchase category")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
    handles, labels_ = ax.get_legend_handles_labels()
    ax.legend(handles, [style.ARM_LABELS[a] for a in order], fontsize=8.5, title=None)
    _save_fig(fig, "06_category_affinity.png")

    # Recency response curve.
    rec = (
        df.groupby(["recency_band", "arm"])["conversion"].mean().unstack("arm")
        .reindex(["0-3m", "4-6m", "7-9m", "10-12m"])
    )
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for arm_name in order:
        ax.plot(rec.index, rec[arm_name], marker="o", lw=2, color=style.PALETTE[arm_name],
                label=style.ARM_LABELS[arm_name])
    ax.set_title("Conversion rate by recency of last purchase")
    ax.set_xlabel("Recency band")
    ax.set_ylabel("Conversion rate")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
    ax.legend(fontsize=8.5)
    _save_fig(fig, "07_recency_response.png")

    # ------------------------------------------------------------------ #
    # 5. Summary statistics that the reports quote
    # ------------------------------------------------------------------ #
    summary = {
        "customers": int(len(df)),
        "conversions": int(df["conversion"].sum()),
        "visits": int(df["visit"].sum()),
        "overall_conversion_rate": float(df["conversion"].mean()),
        "historical_value_total": float(df["history"].sum()),
        "campaign_revenue_total": float(df["spend"].sum()),
        "avg_order_value_converters": float(df.loc[df.spend > 0, "spend"].mean()),
        "median_order_value_converters": float(df.loc[df.spend > 0, "spend"].median()),
        "top_10pct_value_share": float(pareto.loc[pareto.top_pct_customers == 0.10, "value_share"].iloc[0]),
        "top_20pct_value_share": float(pareto.loc[pareto.top_pct_customers == 0.20, "value_share"].iloc[0]),
        "share_newbie": float(df["newbie"].mean()),
        "share_multichannel": float(df["is_multichannel"].mean()),
        "value_tier_customers": value_profile.set_index("value_tier")["customers"].to_dict(),
    }
    (settings.paths.resolve(settings.paths.artifacts_dir) / "eda_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    out["summary"] = summary
    return out
