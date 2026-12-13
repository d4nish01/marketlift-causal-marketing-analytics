-- 03_experiment_readout.sql
-- Arm-level readout of the randomised experiment, with 95% Wald intervals.
-- Numbers here are descriptive; formal hypothesis tests live in
-- src/marketlift/stats/experiment.py.

CREATE OR REPLACE TABLE analytics.experiment_readout AS
WITH base AS (
    SELECT
        split,
        arm,
        COUNT(*)                                   AS customers,
        SUM(visit)                                 AS visits,
        SUM(conversion)                            AS conversions,
        SUM(spend)                                 AS revenue,
        AVG(visit::DOUBLE)                         AS visit_rate,
        AVG(conversion::DOUBLE)                    AS conversion_rate,
        AVG(spend)                                 AS revenue_per_customer,
        STDDEV_SAMP(spend)                         AS spend_sd
    FROM analytics.customer_360
    GROUP BY 1, 2
),
intervals AS (
    SELECT
        *,
        1.96 * SQRT(conversion_rate * (1 - conversion_rate) / customers) AS conv_se,
        1.96 * SQRT(visit_rate * (1 - visit_rate) / customers)           AS visit_se
    FROM base
),
control AS (
    SELECT
        split,
        conversion_rate AS control_conversion_rate,
        visit_rate      AS control_visit_rate,
        revenue_per_customer AS control_rpc
    FROM intervals
    WHERE arm = 'control'
)
SELECT
    i.split,
    i.arm,
    i.customers,
    i.conversions,
    i.visits,
    ROUND(i.conversion_rate, 5)                              AS conversion_rate,
    ROUND(i.conversion_rate - i.conv_se, 5)                  AS conversion_ci_low,
    ROUND(i.conversion_rate + i.conv_se, 5)                  AS conversion_ci_high,
    ROUND(i.visit_rate, 5)                                   AS visit_rate,
    ROUND(i.visit_rate - i.visit_se, 5)                      AS visit_ci_low,
    ROUND(i.visit_rate + i.visit_se, 5)                      AS visit_ci_high,
    ROUND(i.revenue, 2)                                      AS revenue,
    ROUND(i.revenue_per_customer, 4)                         AS revenue_per_customer,
    ROUND(i.conversion_rate - c.control_conversion_rate, 5)  AS abs_lift_vs_control,
    ROUND(i.conversion_rate / NULLIF(c.control_conversion_rate, 0), 4) AS relative_lift_vs_control,
    ROUND((i.conversion_rate - c.control_conversion_rate) * i.customers, 1)
                                                             AS incremental_conversions,
    ROUND((i.revenue_per_customer - c.control_rpc) * i.customers, 2)
                                                             AS incremental_revenue
FROM intervals i
JOIN control c USING (split)
ORDER BY i.split, i.arm;
