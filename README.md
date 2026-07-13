# Credit Risk Scorecard

An end-to-end credit risk analytics project: clean a real loan-applicant
dataset, analyze default risk with SQL, build an interpretable risk
scorecard the way a bank risk team actually would, benchmark it against
a stronger black-box model, explain the black-box model with SHAP, and
surface the findings in a dashboard.

**Tech stack:** Python (pandas, scikit-learn, XGBoost, SHAP) · SQL (SQLite,
CTEs, window functions) · interactive HTML/JS dashboard.

## Why this project

Credit risk teams answer one question for a living: *how likely is this
applicant to default, and how do we explain that to a regulator?* This
project works that question end-to-end on a real 150K-row dataset of
loan applicants, rather than just fitting a classifier and reporting
accuracy.

## Dataset

[**"Give Me Some Credit"**](https://www.kaggle.com/c/GiveMeSomeCredit) —
a 2011 Kaggle competition dataset of 150,000 anonymized loan applicants,
labeled with whether they experienced serious delinquency (90+ days past
due) within two years. 10 features covering credit utilization, age,
prior delinquency history, debt ratio, income, and number of credit
lines/loans. Used here for portfolio/learning purposes.

## Repository structure

```
credit-risk-scorecard/
├── data/
│   ├── raw/cs-training.csv          # original dataset
│   └── processed/                   # cleaned CSV + SQLite DB + model artifacts
├── sql/                              # 5 standalone .sql analysis queries
├── src/
│   ├── data_cleaning.py
│   ├── woe_scorecard.py              # WOE/IV binning
│   ├── modeling.py                   # logistic scorecard + XGBoost
│   ├── shap_analysis.py
│   └── export_powerbi_tables.py      # flat CSVs for Power BI import
├── dashboard/
│   └── credit_risk_dashboard.html    # open this directly in a browser
├── powerbi/                           # Power BI-ready CSVs + setup README
├── notebooks/eda.ipynb               # exploratory analysis, runs end-to-end
├── reports/                           # generated metrics, coefficients, figures
├── tests/test_pipeline.py            # 8 pytest sanity checks
└── requirements.txt
```

## How to run it

```bash
pip install -r requirements.txt
python src/data_cleaning.py          # data/raw -> data/processed/credit_clean.csv
python src/modeling.py               # trains both models, writes reports/
python src/shap_analysis.py          # SHAP plots -> reports/figures/
python src/export_powerbi_tables.py  # CSVs -> powerbi/
python -m pytest tests/ -v           # 8 sanity checks
```
Then open `dashboard/credit_risk_dashboard.html` in any browser, or open
the `powerbi/` folder in Power BI Desktop (setup instructions in
`powerbi/README.md`). The SQL queries in `sql/` can be run against
`data/processed/credit_risk.db` with any SQLite client, e.g.
`sqlite3 data/processed/credit_risk.db < sql/01_default_rate_by_age_bracket.sql`.

## 1. Data cleaning

The raw data has several documented real-world issues, each handled
explicitly (see `src/data_cleaning.py` for the reasoning behind each
choice) rather than silently dropped:

| Issue | Rows affected | Handling |
|---|---|---|
| Exact duplicate rows | 609 | Dropped |
| `age == 0` | 1 | Dropped (too rare to impute) |
| Sentinel values (96/98) in delinquency-count columns | 269 | Capped at the 99.5th percentile of genuine values |
| Missing `MonthlyIncome` | 29,731 (19.8%) | Imputed with median by age-decade × has-dependents group |
| Missing `NumberOfDependents` | 3,924 (2.6%) | Imputed as 0, flagged with `dependents_missing_flag` |
| Extreme outliers in utilization / debt ratio | — | Capped at 99.5th percentile, not removed |

Net: 149,390 clean rows from 150,000 raw (610 dropped, all duplicates or
the one impossible age value — everything else was repaired and kept).

## 2. SQL analysis (`sql/`)

Five queries answer real portfolio-risk questions before any model is
trained, using CTEs and window functions (`NTILE`, `RANK`):

- **Age**: default rate falls from **11.9%** (18-29) to **2.3%** (70+) —
  more than 5x difference across the age range.
- **Income**: bottom income quintile defaults at **9.5%** vs. **4.6%**
  for the top quintile.
- **Riskiest segment**: 30-39 year-olds with high revolving utilization
  (≥0.7) default at **23.1%** — over 3x the portfolio average.
- **Prior delinquency is the dominant signal**: applicants with 3+ prior
  late-payment events default at **45.1%**, a **6.7x lift** over the
  portfolio average of 6.7%. Applicants with zero prior delinquency
  default at just 2.7%.

## 3. WOE / Information Value (`src/woe_scorecard.py`)

Weight-of-Evidence binning with Information Value ranking — the standard
feature-importance technique used in bank scorecard-building, computed
*before* any model is trained.

One real methodological issue surfaced here: three of the delinquency-count
columns are 94-95% zero-valued. Naive quantile binning collapses these
into a single bin (since every quantile boundary lands on the same
repeated value), which would make a genuinely strong predictor look
completely uninformative (IV = 0). These features were given manual,
business-driven bin edges instead (e.g. `0 / 1 / 2 / 3+`) — which is
also how real scorecards typically handle skewed count variables — and
the IV jumped from 0 to a clearly informative range.

| Feature | Information Value | Interpretation |
|---|---|---|
| revolving_utilization | 1.118 | extremely strong |
| late_90_plus_count | 0.879 | extremely strong |
| late_30_59_count | 0.753 | extremely strong |
| late_60_89_count | 0.599 | extremely strong |
| age | 0.258 | medium |
| debt_ratio | 0.074 | weak |
| monthly_income | 0.072 | weak |
| open_credit_lines | 0.071 | weak |
| real_estate_loans | 0.057 | weak |
| dependents | 0.033 | weak |

The four delinquency/utilization features score above the conventional
0.5 "check for leakage" threshold — but this isn't leakage. They're
direct measures of past repayment behavior, which is legitimately the
strongest available predictor of future default; the threshold exists
to catch accidental target leakage, not to rule out features that are
just genuinely very informative.

## 4. Models (`src/modeling.py`)

| Model | AUC-ROC | Gini | KS statistic |
|---|---|---|---|
| Logistic Regression on WOE features (interpretable scorecard) | 0.858 | 0.717 | 0.565 |
| XGBoost on raw features (black-box benchmark) | 0.868 | 0.736 | 0.589 |

Evaluated on a held-out 25% test set, using the three metrics actually
used in credit scoring (not accuracy, which is close to meaningless on a
93/7 imbalanced target). XGBoost wins by roughly **1 point of AUC**.
That's the actual interpretability-vs-performance tradeoff for this
dataset: the fully auditable, point-scorable logistic model gives up
very little accuracy. In a regulated lending context, that's normally
the right trade.

WOE transformation was fit only on the training set and applied to the
test set using the training-fitted bin edges — refitting WOE bins on
test data would leak label information through the bin boundaries
themselves, which is an easy mistake in scorecard pipelines.

## 5. SHAP interpretability (`src/shap_analysis.py`)

SHAP explains the XGBoost model's individual predictions, which the
model architecture itself can't otherwise provide (unlike the logistic
scorecard, where the WOE coefficients already explain every prediction
directly). Global ranking by mean |SHAP value| matches the IV ranking
closely — `revolving_utilization` dominates, followed by the delinquency
counts and age — which is a useful cross-check that two independent
methods agree on what's actually driving risk.

See `reports/figures/shap_summary.png` and
`reports/figures/shap_waterfall_highest_risk_applicant.png`.

## 6. Dashboard

`dashboard/credit_risk_dashboard.html` — a single self-contained HTML
file (no server needed) with a portfolio default-rate gauge, segment
risk breakdowns, the delinquency-lift chart, SHAP feature importance,
and the model comparison, all built from the numbers above. Built as a
portable substitute for Power BI/Tableau, which aren't installable in
this build environment.

`powerbi/` has the same analysis as flat, Power-BI-ready CSVs (Get Data
→ Text/CSV): a full 149,390-row applicant-level fact table with every
dimension (age bracket, income quintile, utilization bucket, risk band)
already pre-computed as a column — so you can build your own
visuals/slicers/DAX measures rather than just recreating static charts —
plus the same pre-aggregated summary tables shown in the HTML dashboard.
See `powerbi/README.md` for import steps and suggested visuals.

A formal model validation note (MRM-style, 5 pages) is in `reports/model_validation_note.docx`.

## Limitations

- **Dataset age and scope**: this is a 2011 US consumer-lending dataset,
  not UK/Barclays data, and reflects pre-2011 underwriting/macro
  conditions. Findings demonstrate methodology, not a deployable model.
- **No time dimension**: there's no application date, so nothing here
  models how risk drifts over time (a real concern for any production
  scorecard, and the kind of thing regulators specifically ask about).
- **Imputation choices are debatable**: median-by-group imputation for
  missing income is a reasonable default, not the only valid one — a
  more rigorous approach would compare several imputation strategies'
  effect on model performance rather than picking one.
- **Sentinel-value capping is a judgment call**: treating 96/98 as
  "high but real" rather than dropping those ~270 rows assumes they're
  an export artifact rather than genuine extreme values; this can't be
  verified without the original data dictionary.
- **No fairness/disparate-impact analysis**: age and income are both
  strong predictors here, and in a real lending context that raises
  fair-lending considerations (e.g. age as a protected characteristic in
  many jurisdictions) that this project doesn't address but a production
  scorecard would have to.
- **Dashboard is static**, not connected to a live data source — it's
  built from the analysis outputs, not a refreshable BI report.

## License

MIT
