-- 02_default_rate_by_income_quintile.sql
-- Question: Is default risk concentrated in lower-income segments?
-- Uses the NTILE window function to split applicants into 5 equal-sized
-- income groups, then a second pass aggregates default rate per group.

WITH income_quintiles AS (
    SELECT
        applicant_id,
        default_flag,
        monthly_income,
        NTILE(5) OVER (ORDER BY monthly_income) AS income_quintile
    FROM applicants
)
SELECT
    income_quintile,
    MIN(monthly_income)                            AS min_income_in_group,
    MAX(monthly_income)                            AS max_income_in_group,
    COUNT(*)                                        AS n_applicants,
    SUM(default_flag)                               AS n_defaults,
    ROUND(100.0 * SUM(default_flag) / COUNT(*), 2)  AS default_rate_pct
FROM income_quintiles
GROUP BY income_quintile
ORDER BY income_quintile;
