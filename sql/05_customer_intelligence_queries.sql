-- 05_customer_intelligence_queries.sql
-- Business questions that need subqueries, correlated EXISTS and ranking.
-- Each object is a view so it can be queried directly by a BI tool.

-- Q1. Which arm wins inside each value tier? (window rank over a grouped subquery)
CREATE OR REPLACE VIEW analytics.best_arm_by_value_tier AS
WITH rates AS (
    SELECT
        value_tier,
        arm,
        COUNT(*)                        AS customers,
        AVG(conversion::DOUBLE)         AS conversion_rate,
        AVG(spend)                      AS revenue_per_customer
    FROM analytics.customer_360
    GROUP BY 1, 2
),
ranked AS (
    SELECT *, RANK() OVER (PARTITION BY value_tier ORDER BY conversion_rate DESC) AS rnk
    FROM rates
)
SELECT value_tier, arm AS best_arm, customers, conversion_rate, revenue_per_customer
FROM ranked
WHERE rnk = 1
ORDER BY value_tier;

-- Q2. Customers who spent above the average of their own value tier in the campaign
-- (scalar subquery inside a correlated comparison).
CREATE OR REPLACE VIEW analytics.above_tier_average_spenders AS
SELECT
    c.customer_id,
    c.value_tier,
    c.arm,
    c.spend,
    (SELECT AVG(c2.spend) FROM analytics.customer_360 c2 WHERE c2.value_tier = c.value_tier)
        AS tier_average_spend
FROM analytics.customer_360 c
WHERE c.spend > (
    SELECT AVG(c3.spend) FROM analytics.customer_360 c3 WHERE c3.value_tier = c.value_tier
)
ORDER BY c.value_tier, c.spend DESC;

-- Q3. New versus returning customers: response by arm, with the overall baseline
-- pulled in as a scalar subquery for comparison.
CREATE OR REPLACE VIEW analytics.newbie_response AS
SELECT
    CASE WHEN newbie = 1 THEN 'New' ELSE 'Returning' END AS customer_type,
    arm,
    COUNT(*)                        AS customers,
    AVG(conversion::DOUBLE)         AS conversion_rate,
    AVG(spend)                      AS revenue_per_customer,
    (SELECT AVG(conversion::DOUBLE) FROM analytics.customer_360) AS overall_conversion_rate
FROM analytics.customer_360
GROUP BY 1, 2
ORDER BY 1, 2;

-- Q4. Customers who visited but did not convert - the largest recoverable pool.
-- Correlated EXISTS against a second outcome table reference.
CREATE OR REPLACE VIEW analytics.visit_without_purchase AS
SELECT
    c.customer_id,
    c.arm,
    c.value_tier,
    c.history,
    c.spend
FROM analytics.customer_360 c
WHERE c.visit = 1
  AND c.conversion = 0
  AND EXISTS (
      SELECT 1 FROM analytics.customer_360 c2
      WHERE c2.customer_id = c.customer_id AND c2.visit = 1
  )
ORDER BY c.history DESC;

-- Q5. Cumulative share of campaign revenue by customer, to show how concentrated
-- the two-week revenue actually is (window frame over an ordered subquery).
CREATE OR REPLACE VIEW analytics.campaign_revenue_concentration AS
WITH ordered AS (
    SELECT customer_id, arm, spend,
           ROW_NUMBER() OVER (ORDER BY spend DESC, customer_id) AS rn,
           SUM(spend) OVER ()                                   AS total_spend,
           COUNT(*) FILTER (WHERE spend > 0) OVER ()            AS converters
    FROM analytics.customer_360
)
SELECT
    rn,
    customer_id,
    arm,
    spend,
    ROUND(rn * 1.0 / converters, 4)                            AS share_of_converters,
    ROUND(SUM(spend) OVER (ORDER BY rn) / NULLIF(total_spend, 0), 4) AS cumulative_revenue_share
FROM ordered
WHERE spend > 0
ORDER BY rn;
