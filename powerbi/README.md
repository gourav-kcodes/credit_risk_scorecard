# Power BI Setup

This folder has everything needed to rebuild `credit_risk_dashboard.html`
as an actual Power BI report — both a row-level fact table (to build your
own visuals/slicers) and the same pre-aggregated numbers shown in the
HTML version (to recreate it exactly).

Regenerate all of these any time from the cleaned data with:
```bash
python src/export_powerbi_tables.py
```

## Files

| File | Rows | Use it for |
|---|---|---|
| `applicants_fact_table.csv` | 149,390 | The main table — build your own visuals against this. Every dimension (age bracket, income quintile, utilization bucket, delinquency group, risk band) is already pre-computed as a column. |
| `summary_portfolio_kpis.csv` | 1 | Card visuals (total applicants, default rate, etc.) |
| `summary_default_rate_by_age.csv` | 6 | Bar chart — default rate by age bracket |
| `summary_default_rate_by_income.csv` | 5 | Bar chart — default rate by income quintile |
| `summary_risk_segments_age_utilization.csv` | 18 | Table/matrix — ranked risk segments |
| `summary_default_rate_by_delinquency_history.csv` | 3 | Bar chart — the delinquency-history finding |
| `summary_model_performance.csv` | 6 (long format) | Clustered bar — model comparison (model × metric × value) |
| `summary_shap_feature_importance.csv` | 10 | Horizontal bar — feature importance |

## Importing

1. Power BI Desktop → **Get Data → Text/CSV** → select a file → **Load**.
   Repeat for each file you want (or load all of them — they're small
   except the fact table).
2. Power BI will auto-detect types. Worth checking manually:
   - `default_flag` → should load as a **Whole Number**, not text.
   - `*_pct`, `xgb_score`, `value` columns → **Decimal Number**.
   - Everything ending in `_bracket`, `_quintile`, `_bucket`, `_group`,
     `_band`, `_label`, `_split` → **Text** (these are categorical, even
     though some sort alphabetically in a misleading order — see below).
3. **Fix category sort order** (age_bracket, income_quintile, risk_band
   etc. will sort alphabetically by default, e.g. "18-29" before "70+"
   is fine, but "Q1" through "Q5" will sort fine too — the one that
   *will* sort wrong is `utilization_bucket`, since "high" < "low" <
   "medium" alphabetically). In Power BI: select the column → **Column
   tools → Sort by column** → create a small index table or use
   `risk_rank`/a manual rank column as the sort key.

## Suggested visuals

- **Card**: `summary_portfolio_kpis.csv` → `portfolio_default_rate_pct`
- **Clustered bar**: `summary_default_rate_by_age.csv`, x = `age_bracket`, y = `default_rate_pct`
- **Clustered bar**: `summary_default_rate_by_income.csv`, x = `income_quintile`, y = `default_rate_pct`
- **Matrix**: `summary_risk_segments_age_utilization.csv`, rows = `age_bracket`, columns = `utilization_bucket`, values = `default_rate_pct`
- **Clustered bar**: `summary_model_performance.csv`, x = `metric`, y = `value`, legend = `model`
- **Slicers on the fact table**: `age_bracket`, `income_quintile`, `utilization_bucket`, `delinquency_history_group`, `risk_band`, `data_split` — drop any of these as a slicer and every other visual built from the fact table filters live.

## Honest caveat on `xgb_score`

`xgb_score` is computed for **every** applicant using the model trained
on the 75% training split. For the 112,042 rows where `data_split =
train`, that score is in-sample (the model has seen that row's label
during training) — fine for descriptive dashboards, not a fair measure
of real-world model performance. For an unbiased view of how good the
model actually is, filter `data_split = test` first (37,348 rows) before
trusting any default-rate-vs-score-band comparison.
