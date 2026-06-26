-- 01_default_rate_by_age_bracket.sql
-- Question: How does default rate vary across age groups?
-- Uses a CTE to bucket applicants, then aggregates.

WITH age_buckets AS (
    SELECT
        applicant_id,
        default_flag,
        CASE
            WHEN age < 30 THEN '18-29'
            WHEN age < 40 THEN '30-39'
            WHEN age < 50 THEN '40-49'
            WHEN age < 60 THEN '50-59'
            WHEN age < 70 THEN '60-69'
            ELSE '70+'
        END AS age_bracket
    FROM applicants
)
SELECT
    age_bracket,
    COUNT(*)                                   AS n_applicants,
    SUM(default_flag)                          AS n_defaults,
    ROUND(100.0 * SUM(default_flag) / COUNT(*), 2) AS default_rate_pct
FROM age_buckets
GROUP BY age_bracket
ORDER BY
    CASE age_bracket
        WHEN '18-29' THEN 1 WHEN '30-39' THEN 2 WHEN '40-49' THEN 3
        WHEN '50-59' THEN 4 WHEN '60-69' THEN 5 ELSE 6
    END;
