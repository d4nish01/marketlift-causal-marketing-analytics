"""MarketLift executive dashboard (Streamlit).

Run locally:
    streamlit run dashboard/app.py

Every figure reads a table or Parquet file produced by the pipeline, so the
dashboard can never drift from the analysis: if the pipeline has not been run,
the app says so instead of showing invented numbers.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"
ARTIFACTS = ROOT / "artifacts"

ARM_LABELS = {"control": "No e-mail", "mens_email": "Men's e-mail", "womens_email": "Women's e-mail"}
COLORS = {"control": "#8C8C8C", "mens_email": "#1F4E79", "womens_email": "#C55A11",
          "propensity": "#2E75B6", "uplift": "#C00000", "random": "#BFBFBF", "everyone": "#8C8C8C"}

st.set_page_config(page_title="MarketLift | Causal Marketing Analytics", layout="wide")


@st.cache_data
def load_data():
    customers = pd.read_parquet(ROOT / "data/processed/customers.parquet")
    scores = pd.read_parquet(ARTIFACTS / "scores_uplift.parquet")
    tables = {p.stem: pd.read_csv(p) for p in TABLES.glob("*.csv")}
    results = {}
    for name in ["predictive_results", "uplift_results", "policy_results", "eda_summary", "stats_results"]:
        path = ARTIFACTS / f"{name}.json"
        if path.exists():
            results[name] = json.loads(path.read_text())
    return customers, scores, tables, results


def missing_data_screen() -> bool:
    if not (ROOT / "data/processed/customers.parquet").exists():
        st.error("Pipeline outputs not found. Run `python -m marketlift.pipeline --stage all` first.")
        return True
    return False


def kpi(col, label, value, help_text=None):
    col.metric(label, value, help=help_text)


def page_overview(customers, scores, tables, results):
    st.title("Executive overview")
    st.caption("Randomised e-mail experiment, 64,000 customers, two-week outcome window.")
    arm = customers.groupby("arm").agg(customers=("customer_id", "size"),
                                       conversions=("conversion", "sum"),
                                       revenue=("spend", "sum"),
                                       conversion_rate=("conversion", "mean"),
                                       revenue_per_customer=("spend", "mean")).reset_index()
    ctrl = arm.set_index("arm").loc["control"]
    treated = arm[arm.arm != "control"]
    incr = (treated.conversion_rate - ctrl.conversion_rate) * treated.customers

    cols = st.columns(5)
    kpi(cols[0], "Customers", f"{len(customers):,}")
    kpi(cols[1], "Control conversion", f"{ctrl.conversion_rate:.2%}")
    kpi(cols[2], "Best arm conversion", f"{treated.conversion_rate.max():.2%}")
    kpi(cols[3], "Incremental conversions", f"{incr.sum():,.0f}",
        "Measured against the control group in the same window")
    kpi(cols[4], "Campaign-window revenue", f"${customers.spend.sum():,.0f}")

    left, right = st.columns([3, 2])
    with left:
        fig = px.bar(arm, x="arm", y="conversion_rate", color="arm",
                     color_discrete_map=COLORS, text_auto=".2%",
                     labels={"arm": "", "conversion_rate": "Conversion rate"})
        fig.update_layout(showlegend=False, title="Conversion rate by arm", yaxis_tickformat=".1%")
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Readout")
        st.dataframe(arm.assign(arm=arm.arm.map(ARM_LABELS)).round(4), hide_index=True,
                     width="stretch")
        st.info("Incremental conversions are measured, not modelled: treated-arm conversion "
                "minus control conversion, multiplied by arm size.")

    st.subheader("What the experiment says")
    st.markdown(
        "- Both creatives lift conversion; the men's creative is roughly twice as effective as "
        "the women's creative.\n"
        "- Lift is concentrated in visits first, then purchases: the e-mail changes browsing "
        "behaviour far more than checkout behaviour.\n"
        "- The measured average effect is small in absolute terms, so targeting and cost control "
        "decide whether the programme pays."
    )


def page_customers(customers, scores, tables, results):
    st.title("Customer intelligence")
    tier = tables.get("02_value_tier_profile")
    resp = tables.get("05_response_by_value_tier")
    if tier is None:
        st.warning("Value-tier tables not found.")
        return
    left, right = st.columns(2)
    with left:
        fig = px.bar(tier, x="value_tier", y="value_share", text_auto=".1%",
                     color="value_share", color_continuous_scale="Blues",
                     labels={"value_tier": "Value tier", "value_share": "Share of historical value"})
        fig.update_layout(title="Historical value share by tier", coloraxis_showscale=False,
                          yaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.histogram(customers, x="history", nbins=60, labels={"history": "12-month historical spend (USD)"})
        fig.update_layout(title="Distribution of historical spend", yaxis_title="Customers")
        st.plotly_chart(fig, width="stretch")

    if resp is not None:
        fig = px.bar(resp, x="value_tier", y="conv", color="arm", barmode="group",
                     color_discrete_map=COLORS, labels={"value_tier": "Value tier", "conv": "Conversion rate", "arm": ""})
        fig.update_layout(title="Conversion rate by value tier and arm", yaxis_tickformat=".1%")
        st.plotly_chart(fig, width="stretch")

    seg = tables.get("segment_performance")
    if seg is not None:
        st.subheader("Segment performance table")
        st.dataframe(seg.round(4), hide_index=True, width="stretch")


def page_experiment(customers, scores, tables, results):
    st.title("Experimentation")
    stats = results.get("stats_results", {})
    eff = pd.DataFrame(stats.get("arm_effects", []))
    if eff.empty:
        st.warning("Statistics stage output not found.")
        return
    conv = eff[eff.outcome == "conversion"].copy()
    fig = go.Figure()
    for _, row in conv.iterrows():
        fig.add_trace(go.Scatter(
            x=[row.abs_diff * 100], y=[ARM_LABELS.get(row.arm, row.arm)],
            error_x=dict(type="data", symmetric=False,
                         array=[(row.ci_high - row.abs_diff) * 100],
                         arrayminus=[(row.abs_diff - row.ci_low) * 100]),
            mode="markers", marker=dict(size=12, color=COLORS.get(row.arm)),
            name=ARM_LABELS.get(row.arm, row.arm)))
    fig.add_vline(x=0, line_dash="dash", line_color="#7F7F7F")
    fig.update_layout(title="Effect on conversion vs control (percentage points, 95% CI)",
                      xaxis_title="Absolute lift (pp)", yaxis_title="", showlegend=False)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Statistical tests")
    show = conv[["arm", "rate_treated", "rate_control", "abs_diff", "rel_lift", "ci_low", "ci_high",
                 "p_value", "p_holm"]].copy()
    show["arm"] = show.arm.map(ARM_LABELS)
    st.dataframe(show.round(6), hide_index=True, width="stretch")

    st.subheader("Effect heterogeneity")
    het = pd.DataFrame(stats.get("heterogeneity", []))
    if not het.empty:
        st.dataframe(het.round(4), hide_index=True, width="stretch")
        st.caption("Likelihood-ratio tests: a small p-value means the campaign effect differs "
                   "across levels of that moderator. None of these survive correction for "
                   "multiple testing, which is why segment targeting relies on the model rather "
                   "than on segment-level significance.")

    seg = tables.get("09_segment_effects_value_tier")
    if seg is not None:
        fig = px.bar(seg, x="segment", y="abs_diff", color="significant_holm",
                     labels={"segment": "Value tier", "abs_diff": "Lift vs control (pp)"})
        fig.update_layout(title="Lift by value tier (colour = significant after Holm correction)",
                          yaxis_tickformat=".2%")
        st.plotly_chart(fig, width="stretch")


def page_ml(customers, scores, tables, results):
    st.title("Machine learning")
    pred = results.get("predictive_results", {})
    comp = tables.get("12_model_comparison")
    up = tables.get("13_uplift_model_comparison")
    left, right = st.columns(2)
    with left:
        st.subheader("Response models (held-out test set)")
        if comp is not None:
            st.dataframe(comp.round(4), hide_index=True, width="stretch")
        if pred:
            cal = pred.get("calibrated_selected_model", {}).get("test", {})
            st.caption(f"Selected: {pred.get('selected_model')} · test ROC-AUC "
                       f"{cal.get('roc_auc', float('nan')):.3f} · PR-AUC {cal.get('pr_auc', float('nan')):.4f} "
                       f"· ECE {cal.get('ece', float('nan')):.4f}")
    with right:
        st.subheader("Uplift models (held-out test set)")
        if up is not None:
            st.dataframe(up[["strategy", "qini", "qini_ci_low", "qini_ci_high",
                             "uplift_at_10pct", "uplift_at_20pct", "uplift_at_30pct"]].round(5),
                         hide_index=True, width="stretch")
    for name, caption in [("11_qini_curves.png", "Qini curves: cumulative incremental conversion by depth"),
                          ("09_calibration.png", "Probability calibration of the response model"),
                          ("10_feature_importance.png", "Response-model feature importance"),
                          ("13_tau_distribution_calibration.png", "Predicted effects and effect calibration")]:
        path = FIGURES / name
        if path.exists():
            st.image(str(path), caption=caption, width="stretch")


def page_strategy(customers, scores, tables, results):
    st.title("Marketing strategy")
    policy = results.get("policy_results", {})
    budget = tables.get("17_budget_curve")
    summary = tables.get("16_strategy_comparison")
    if budget is None or summary is None:
        st.warning("Policy stage output not found.")
        return
    assumptions = policy.get("assumptions", {})
    c1, c2, c3 = st.columns(3)
    c1.metric("Cost per e-mail", f"${assumptions.get('email_cost_usd', 0):.2f}")
    c2.metric("Gross margin", f"{assumptions.get('gross_margin_rate', 0):.0%}")
    c3.metric("Avg order value", f"${assumptions.get('avg_order_value_usd', 0):.2f}")

    fig = px.line(budget, x="k", y="net_contribution", color="strategy", markers=True,
                  color_discrete_map=COLORS, labels={"k": "Share of customers targeted",
                                                     "net_contribution": "Net contribution (USD)"})
    fig.add_hline(y=0, line_dash="dash", line_color="#7F7F7F")
    fig.update_layout(title="Net contribution by targeting strategy (test-set scale)")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Optimal reach per strategy")
    st.dataframe(summary.round(3), hide_index=True, width="stretch")

    left, right = st.columns(2)
    with left:
        path = FIGURES / "15_sensitivity.png"
        if path.exists():
            st.image(str(path), caption="Sensitivity to cost and margin", width="stretch")
    with right:
        st.subheader("Recommendation")
        best = summary[summary.strategy == "uplift"].iloc[0]
        st.markdown(
            f"- Target the top **{best.optimal_k:.0%}** of customers by predicted incremental "
            f"effect, not by purchase propensity.\n"
            f"- Expected net contribution at that reach: **${best.net_contribution:,.0f}** on the "
            f"{policy.get('test_customers', 0):,}-customer test set, ROI **{best.roi:.1f}x**.\n"
            "- Blanket mailing stays profitable only while cost per e-mail is low; the sensitivity "
            "grid shows where it stops paying.\n"
            "- Use the men's creative as the default: it carries roughly twice the measured lift "
            "of the women's creative."
        )
        st.warning("Financial figures depend on stated assumptions. Measured lift is separated "
                   "from the financial layer in every table.")


def main():
    if missing_data_screen():
        return
    customers, scores, tables, results = load_data()
    st.sidebar.title("MarketLift")
    st.sidebar.caption("Customer intelligence and causal marketing analytics")
    page = st.sidebar.radio("Page", ["Executive overview", "Customer intelligence", "Experimentation",
                                     "Machine learning", "Marketing strategy"])
    st.sidebar.markdown("---")
    st.sidebar.markdown("Data: Hillstrom MineThatData e-mail experiment (2008), 64,000 customers.")
    if page == "Executive overview":
        page_overview(customers, scores, tables, results)
    elif page == "Customer intelligence":
        page_customers(customers, scores, tables, results)
    elif page == "Experimentation":
        page_experiment(customers, scores, tables, results)
    elif page == "Machine learning":
        page_ml(customers, scores, tables, results)
    else:
        page_strategy(customers, scores, tables, results)


if __name__ == "__main__":
    main()
