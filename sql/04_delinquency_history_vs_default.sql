-- 04_delinquency_history_vs_default.sql
-- Question: How strongly does *any* prior delinquency (30-59, 60-89, or
-- 90+ days late) predict eventual serious default? This is the single
-- strongest signal in most credit scorecards, so it's worth quantifying
-- directly before any modeling.

WITH flagged AS (
    SELECT
        applicant_id,
        default_flag,
        (late_30_59_count + late_60_89_count + late_90_plus_count) AS total_late_events,
        CASE
            WHEN (late_30_59_count + late_60_89_count + late_90_plus_count) = 0 THEN 'no prior delinquency'
            WHEN (late_30_59_count + late_60_89_count + late_90_plus_count) <= 2 THEN '1-2 late events'
            ELSE '3+ late events'
        END AS delinquency_history
    FROM applicants
)
SELECT
    delinquency_history,
    COUNT(*)                                        AS n_applicants,
    SUM(default_flag)                               AS n_defaults,
    ROUND(100.0 * SUM(default_flag) / COUNT(*), 2)  AS default_rate_pct,
    -- Lift vs the portfolio-wide average default rate, computed inline
    -- with a scalar subquery so the comparison is self-contained.
    ROUND(
        (100.0 * SUM(default_flag) / COUNT(*)) /
        (SELECT 100.0 * SUM(default_flag) / COUNT(*) FROM applicants), 2
    ) AS lift_vs_portfolio_avg
FROM flagged
GROUP BY delinquency_history
ORDER BY default_rate_pct DESC;
