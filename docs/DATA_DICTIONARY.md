# Data dictionary

## Source file

`data/raw/hillstrom.csv` - Hillstrom MineThatData e-mail experiment (March 2008).
64,000 rows, 12 columns, no missing values, MD5 `0af45f3c7ee495ed5654b398b1aab809`.

## Raw fields

| Field | Type | Definition | Values |
| --- | --- | --- | --- |
| `recency` | integer | Months since the customer's last purchase | 1-12 |
| `history_segment` | category | Banded 12-month historical spend | 7 bands, `1) $0 - $100` to `7) $1,000 +` |
| `history` | float | 12-month historical spend before the campaign (USD) | 29.99-3,345.93 |
| `mens` | binary | Bought men's merchandise in the past 12 months | 0/1 |
| `womens` | binary | Bought women's merchandise in the past 12 months | 0/1 |
| `zip_code` | category | Residential class | Urban, Surburban, Rural |
| `newbie` | binary | Customer acquired within the last 12 months | 0/1 |
| `channel` | category | Primary purchase channel | Web, Phone, Multichannel |
| `segment` | category | Randomised arm | `Mens E-Mail`, `Womens E-Mail`, `No E-Mail` |
| `visit` | binary | Visited the website in the two weeks after the campaign | 0/1 |
| `conversion` | binary | Purchased in the two weeks after the campaign | 0/1 |
| `spend` | float | Amount spent in the two-week window (USD) | 0 for non-converters, 29.99-499 for converters |

## Engineered fields (`data/processed/customers.parquet`)

| Field | Type | Definition |
| --- | --- | --- |
| `customer_id` | string | Stable row identifier, `C000000`-`C063999` |
| `arm` | category | `control`, `mens_email`, `womens_email` |
| `arm_label` | category | Original label from the source file |
| `treatment` | int8 | 1 if the customer received any e-mail |
| `history_segment_order` | int8 | Ordinal position of the spend band, 1-7 |
| `history_segment_midpoint` | float | Band midpoint, used for readability only |
| `history_log` | float | `log1p(history)`, compresses the long right tail |
| `history_per_month` | float | `history / recency`, historical spend per month of relationship |
| `is_multichannel` | int8 | 1 if the customer buys through multiple channels |
| `both_categories` | int8 | 1 if the customer bought men's and women's merchandise |
| `recency_band` | category | `0-3m`, `4-6m`, `7-9m`, `10-12m` |
| `value_tier` | category | Quartile of historical spend: Low, Mid, High, Top |
| `split` | category | `train` (60%), `val` (20%), `test` (20%), stratified on arm x conversion |

## Analytical tables (DuckDB, `data/marketlift.duckdb`)

| Table / view | Grain | Purpose |
| --- | --- | --- |
| `analytics.dim_customers` | customer | Pre-treatment attributes and split assignment |
| `analytics.fact_outcomes` | customer | Observed visit, conversion, spend |
| `analytics.customer_360` | customer | Dimension joined to outcomes |
| `analytics.customer_value_scores` | customer | R and M scores, value deciles, Pareto rank |
| `analytics.revenue_concentration` | customer rank | Cumulative share of historical value |
| `analytics.segment_performance` | value tier x arm | Response and value by segment |
| `analytics.experiment_readout` | split x arm | Rates, intervals, lift, incremental revenue |
| `analytics.segment_treatment_effects` | tier x recency x channel | Descriptive segment contrasts |

## Model score artefacts

| File | Columns |
| --- | --- |
| `artifacts/scores_predictive.parquet` | `customer_id`, `split`, `arm`, `treatment`, `conversion`, `visit`, `spend`, `p_response` (calibrated), `p_response_uncalibrated` |
| `artifacts/scores_uplift.parquet` | as above plus `tau_s_learner`, `tau_t_learner`, `tau_x_learner`, `tau_dr_learner`, `tau_causal_forest` (NaN outside validation and test) |

## Definitions that are deliberately not used

* **Frequency (F in RFM):** not recorded; there is no purchase-count field.
* **CLTV:** cannot be computed from a two-week experiment without margin, retention or a repeat-purchase
  horizon. Historical spend is used as a customer-value proxy and labelled as such.
