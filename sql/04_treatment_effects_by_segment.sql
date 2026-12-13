-- 04_treatment_effects_by_segment.sql
-- Segment-level treatment effects for the two creative variants.
-- Effect = arm conversion rate - control conversion rate within the segment.
-- These are descriptive contrasts; the causal models estimate the same
-- quantities with covariate adjustment and uncertainty.

CREATE OR REPLACE TABLE analytics.segment_treatment_effects AS
WITH cells AS (
    SELECT
        value_tier,
        recency_band,
        channel,
        arm,
        COUNT(*)                       AS customers,
        SUM(conversion)                AS conversions,
        AVG(conversion::DOUBLE)        AS conversion_rate,
        AVG(visit::DOUBLE)             AS visit_rate,
        AVG(spend)                     AS revenue_per_customer
    FROM analytics.customer_360
    GROUP BY 1, 2, 3, 4
),
pivoted AS (
    SELECT
        value_tier,
        recency_band,
        channel,
        SUM(CASE WHEN arm = 'control'      THEN customers END)       AS control_customers,
        SUM(CASE WHEN arm = 'mens_email'   THEN customers END)       AS mens_customers,
        SUM(CASE WHEN arm = 'womens_email' THEN customers END)       AS womens_customers,
        MAX(CASE WHEN arm = 'control'      THEN conversion_rate END) AS control_rate,
        MAX(CASE WHEN arm = 'mens_email'   THEN conversion_rate END) AS mens_rate,
        MAX(CASE WHEN arm = 'womens_email' THEN conversion_rate END) AS womens_rate,
        MAX(CASE WHEN arm = 'control'      THEN revenue_per_customer END) AS control_rpc,
        MAX(CASE WHEN arm = 'mens_email'   THEN revenue_per_customer END) AS mens_rpc,
        MAX(CASE WHEN arm = 'womens_email' THEN revenue_per_customer END) AS womens_rpc
    FROM cells
    GROUP BY 1, 2, 3
)
SELECT
    *,
    ROUND(mens_rate - control_rate, 5)      AS mens_abs_effect,
    ROUND(womens_rate - control_rate, 5)    AS womens_abs_effect,
    ROUND(mens_rpc - control_rpc, 4)        AS mens_incr_revenue_per_customer,
    ROUND(womens_rpc - control_rpc, 4)      AS womens_incr_revenue_per_customer,
    RANK() OVER (ORDER BY (mens_rate - control_rate) DESC) AS mens_effect_rank
FROM pivoted
ORDER BY mens_abs_effect DESC;
