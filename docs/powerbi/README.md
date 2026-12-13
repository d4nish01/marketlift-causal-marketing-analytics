# Power BI assets

Power BI Desktop is not available in the environment where this project was built, so no `.pbix` file
is claimed or shipped. What is shipped instead is everything needed to rebuild the report in Power BI
in about fifteen minutes:

| File | Purpose |
| --- | --- |
| `measures.dax` | Every measure used on the five dashboard pages, ready to paste into a model |
| `power_query.pq` | Power Query M queries that load the CSV/Parquet extracts and shape the tables |
| `../reports/tables/*.csv` | Dashboard-ready extracts, one table per page |
| `../../dashboard/app.py` | A working Streamlit implementation of the same five pages |

## Model

Star schema:

* `dim_customers` (customer_id, arm, treatment, recency, history, value_tier, channel, zip_code, split)
* `fact_outcomes` (customer_id, visit, conversion, spend)
* `dim_arm` (arm, arm_label)
* `scores` (customer_id, p_response, tau_s_learner, tau_t_learner, tau_x_learner, tau_dr_learner,
  tau_causal_forest)
* `policy_curve` (k, strategy, incr_conv_rate, n_targeted)

Relationships: `dim_customers[arm]` -> `dim_arm[arm]`; `fact_outcomes[customer_id]` ->
`dim_customers[customer_id]`; `scores[customer_id]` -> `dim_customers[customer_id]`.

## Pages

1. Executive Overview - customer count, conversion rate by arm, incremental conversions, revenue.
2. Customer Intelligence - value tiers, spend distribution, segment response, Pareto curve.
3. Experimentation - arm comparison with confidence intervals, significance table, segment effects.
4. Machine Learning - model metrics, calibration, Qini curves, feature importance.
5. Marketing Strategy - strategy comparison, budget curve, sensitivity heatmap, recommendation text.
