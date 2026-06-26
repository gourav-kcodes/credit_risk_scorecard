"""
data_cleaning.py
-----------------
Cleans the raw "Give Me Some Credit" loan-applicant dataset.

Known data-quality issues in this dataset (documented in the analysis,
not silently patched):

1. 609 exact duplicate rows.
2. 1 record with age == 0 (impossible for a loan applicant).
3. 269 records where the three "days-past-due" columns contain sentinel
   values of 96 or 98 instead of a real count. These are almost certainly
   a data-entry/export artifact, not genuine extreme delinquency, since
   they appear identically across all three columns for the same rows.
4. MonthlyIncome missing for ~19.8% of rows.
5. NumberOfDependents missing for ~2.6% of rows.
6. RevolvingUtilizationOfUnsecuredLines and DebtRatio contain extreme
   outliers (max values in the tens of thousands) that are almost
   certainly data errors for a ratio that should sit roughly in [0, 2].

Each issue is handled explicitly below with a comment on the choice made
and why, rather than dropping rows silently.
"""
import numpy as np
import pandas as pd

RAW_PATH = "data/raw/cs-training.csv"
PROCESSED_PATH = "data/processed/credit_clean.csv"

RENAME_MAP = {
    "SeriousDlqin2yrs": "default_flag",
    "RevolvingUtilizationOfUnsecuredLines": "revolving_utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "late_30_59_count",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "late_90_plus_count",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "late_60_89_count",
    "NumberOfDependents": "dependents",
}


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df = df.rename(columns=RENAME_MAP)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    n_start = len(df)

    # 1. Drop exact duplicates.
    df = df.drop_duplicates()

    # 2. Drop the single age == 0 record — not a plausible adult applicant
    #    and too rare (n=1) to impute safely.
    df = df[df["age"] > 0]

    # 3. Sentinel 96/98 values in the three delinquency-count columns.
    #    Cap them at a "high but real" value (the 99.5th percentile of the
    #    remaining genuine values) instead of dropping ~270 rows outright,
    #    since the rows are otherwise complete and the default rate among
    #    them is informative (these applicants are flagged elsewhere too).
    late_cols = ["late_30_59_count", "late_60_89_count", "late_90_plus_count"]
    for col in late_cols:
        genuine = df.loc[~df[col].isin([96, 98]), col]
        cap = genuine.quantile(0.995)
        df.loc[df[col].isin([96, 98]), col] = cap

    # 4. MonthlyIncome: impute with the median *within age decade x
    #    dependents-present* group, which is more realistic than a single
    #    global median. Falls back to global median for any group with no
    #    observed income (shouldn't happen at this sample size).
    df["income_missing_flag"] = df["monthly_income"].isna().astype(int)
    age_decade = (df["age"] // 10) * 10
    has_dependents = (df["dependents"].fillna(0) > 0).astype(int)
    group_median = df.groupby([age_decade, has_dependents])["monthly_income"].transform("median")
    df["monthly_income"] = df["monthly_income"].fillna(group_median)
    df["monthly_income"] = df["monthly_income"].fillna(df["monthly_income"].median())

    # 5. NumberOfDependents: missing is plausibly "0 dependents reported"
    #    more often than a true unknown — impute with 0 and flag it so the
    #    model can still learn from "was this reported at all".
    df["dependents_missing_flag"] = df["dependents"].isna().astype(int)
    df["dependents"] = df["dependents"].fillna(0)

    # 6. Cap extreme outliers in ratio columns at the 99.5th percentile
    #    rather than removing rows — these are typically caused by a
    #    near-zero income denominator, and the rows still carry a valid
    #    default label that's useful at the capped value.
    for col in ["revolving_utilization", "debt_ratio"]:
        cap = df[col].quantile(0.995)
        df[col] = df[col].clip(upper=cap)

    n_end = len(df)
    print(f"[clean] rows: {n_start} -> {n_end} ({n_start - n_end} dropped)")
    return df.reset_index(drop=True)


def main():
    df_raw = load_raw()
    df_clean = clean(df_raw)
    df_clean.to_csv(PROCESSED_PATH, index_label="applicant_id")
    print(f"[clean] wrote {PROCESSED_PATH} with shape {df_clean.shape}")
    print(df_clean.isna().sum().sum(), "missing values remaining")


if __name__ == "__main__":
    main()
