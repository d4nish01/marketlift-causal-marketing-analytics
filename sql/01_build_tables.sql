-- 01_build_tables.sql
-- Loads the engineered Parquet snapshot into DuckDB and separates customer
-- attributes (dimension) from experimental outcomes (fact).

CREATE SCHEMA IF NOT EXISTS analytics;

CREATE OR REPLACE TABLE analytics.customers AS
SELECT * FROM read_parquet('data/processed/customers.parquet');

CREATE OR REPLACE TABLE analytics.dim_customers AS
SELECT
    customer_id,
    arm,
    arm_label,
    treatment,
    recency,
    recency_band,
    history,
    history_log,
    history_per_month,
    history_segment,
    history_segment_order,
    mens,
    womens,
    both_categories,
    newbie,
    zip_code,
    channel,
    is_multichannel,
    value_tier,
    split
FROM analytics.customers;

CREATE OR REPLACE TABLE analytics.fact_outcomes AS
SELECT customer_id, visit, conversion, spend
FROM analytics.customers;

-- One row per customer with pre-treatment attributes and observed outcomes.
CREATE OR REPLACE VIEW analytics.customer_360 AS
SELECT
    d.*,
    f.visit,
    f.conversion,
    f.spend,
    CASE WHEN f.conversion = 1 THEN f.spend ELSE 0 END AS realised_revenue
FROM analytics.dim_customers d
JOIN analytics.fact_outcomes f USING (customer_id);
