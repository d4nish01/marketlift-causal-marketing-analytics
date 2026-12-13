-- 02_customer_segmentation.sql
-- Customer value segmentation built entirely with window functions.
--
-- RFM note: the dataset records recency (months since last purchase) and
-- monetary value (12-month historical spend) but no purchase-frequency count,
-- so only R and M scores are computed. CLTV is not computed either: there is no
-- margin, retention or repeat-purchase horizon in a two-week experiment.

CREATE OR REPLACE VIEW analytics.customer_value_scores AS
WITH scored AS (
    SELECT
        customer_id,
        arm,
        split,
        recency,
        history,
        spend,
        conversion,
        -- R: lower recency is better, so invert the quintile.
        6 - NTILE(5) OVER (ORDER BY recency ASC)  AS r_score,
        NTILE(5) OVER (ORDER BY history ASC)      AS m_score,
        NTILE(10) OVER (ORDER BY history DESC)    AS value_decile,
        ROW_NUMBER() OVER (ORDER BY history DESC, customer_id) AS value_rank,
        COUNT(*) OVER ()                          AS customer_count,
        SUM(history) OVER ()                      AS total_history
    FROM analytics.customer_360
)
SELECT
    *,
    r_score + m_score AS rm_score,
    ROUND(value_rank * 1.0 / customer_count, 4) AS value_rank_pct,
    ROUND(history / NULLIF(total_history, 0), 6) AS history_share
FROM scored;

-- Revenue concentration (Pareto): how much historical value sits in the top X%
-- of customers. Answers "how dependent are we on a small customer base?".
CREATE OR REPLACE VIEW analytics.revenue_concentration AS
WITH ranked AS (
    SELECT
        customer_id,
        history,
        ROW_NUMBER() OVER (ORDER BY history DESC) AS rn,
        SUM(history) OVER () AS total_history,
        COUNT(*) OVER () AS n_customers
    FROM analytics.customer_360
)
SELECT
    rn,
    ROUND(rn * 1.0 / n_customers, 4)                                  AS customer_pct,
    ROUND(SUM(history) OVER (ORDER BY rn) / total_history, 4)         AS cumulative_value_share,
    ROUND(history, 2)                                                 AS customer_history
FROM ranked;

-- Segment-level business view: size, historical value and observed response.
CREATE OR REPLACE TABLE analytics.segment_performance AS
WITH agg AS (
    SELECT
        value_tier,
        arm,
        COUNT(*)                                    AS customers,
        AVG(history)                                AS avg_history,
        SUM(history)                                AS total_history,
        AVG(visit::DOUBLE)                          AS visit_rate,
        AVG(conversion::DOUBLE)                     AS conversion_rate,
        SUM(conversion)                             AS conversions,
        SUM(spend)                                  AS revenue,
        AVG(spend)                                  AS revenue_per_customer
    FROM analytics.customer_360
    GROUP BY 1, 2
),
with_control AS (
    SELECT
        *,
        MAX(CASE WHEN arm = 'control' THEN conversion_rate END)
            OVER (PARTITION BY value_tier) AS control_conversion_rate
    FROM agg
)
SELECT
    value_tier,
    arm,
    customers,
    ROUND(avg_history, 2)                                   AS avg_history,
    ROUND(total_history, 2)                                 AS total_history,
    ROUND(customers * 1.0 / SUM(customers) OVER (), 4)      AS customer_share,
    ROUND(total_history / SUM(total_history) OVER (), 4)    AS value_share,
    ROUND(visit_rate, 5)                                    AS visit_rate,
    ROUND(conversion_rate, 5)                               AS conversion_rate,
    conversions,
    ROUND(revenue, 2)                                       AS revenue,
    ROUND(revenue_per_customer, 4)                          AS revenue_per_customer,
    ROUND(conversion_rate - control_conversion_rate, 5)     AS abs_lift_vs_control,
    ROUND(conversion_rate / NULLIF(control_conversion_rate, 0), 4) AS relative_lift_vs_control,
    RANK() OVER (PARTITION BY arm ORDER BY conversion_rate DESC)   AS response_rank
FROM with_control
ORDER BY value_tier, arm;
