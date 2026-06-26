"""
export_powerbi_tables.py
--------------------------
Rebuilds every number shown in dashboard/credit_risk_dashboard.html as
flat, Power-BI-ready CSVs -- plus a full row-level fact table so the
data can actually be sliced/filtered live in Power BI rather than just
reproducing static charts.

Two kinds of output, both in powerbi/:

1. applicants_fact_table.csv
   One row per applicant (149,390 rows) with pre-computed dimension
   columns (age bracket, income quintile, utilization bucket,
   delinquency history group) already added, plus model risk scores.
   This is the table to build your own visuals, slicers, and matrices
   against in Power BI -- drag any dimension onto rows/columns/filters.

2. Five pre-aggregated summary tables, one per dashboard panel.
   These exist so the dashboard's exact numbers are trivially
   reproducible as simple bar/card visuals without Power BI having to
   recompute any aggregation itself.

Power BI setup notes are in powerbi/README.md.
"""
import json

import joblib
import numpy as np
import pandas as pd

DATA_PATH = "data/processed/credit_clean.csv"
TEST_PRED_PATH = "data/processed/test_predictions.csv"
OUT_DIR = "powerbi"

FEATURES = [
    "revolving_utilization", "age", "late_30_59_count", "debt_ratio",
    "monthly_income", "open_credit_lines", "late_90_plus_count",
    "real_estate_loans", "late_60_89_count", "dependents",
]


def add_dimension_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["age_bracket"] = pd.cut(
        df["age"], bins=[0, 30, 40, 50, 60, 70, 200],
        labels=["18-29", "30-39", "40-49", "50-59", "60-69", "70+"], right=False,
    ).astype(str)

    df["income_quintile"] = pd.qcut(df["monthly_income"], q=5, labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"]).astype(str)

    df["utilization_bucket"] = pd.cut(
        df["revolving_utilization"], bins=[-0.01, 0.3, 0.7, np.inf],
        labels=["low (<0.3)", "medium (0.3-0.7)", "high (>=0.7)"],
    ).astype(str)

    total_late = df["late_30_59_count"] + df["late_60_89_count"] + df["late_90_plus_count"]
    df["delinquency_history_group"] = pd.cut(
        total_late, bins=[-1, 0, 2, np.inf],
        labels=["no prior delinquency", "1-2 late events", "3+ late events"],
    ).astype(str)

    df["default_label"] = df["default_flag"].map({0: "No default", 1: "Default"})
    return df


def score_full_population(df: pd.DataFrame) -> pd.DataFrame:
    """Score every applicant with the saved XGBoost model, and flag which
    rows were in the held-out test set (where the score is genuinely
    out-of-sample) vs. the training set (where it isn't) -- so a Power BI
    user filtering to 'test only' gets an honest performance view, while
    everyone else is still available for descriptive segment analysis."""
    xgb_model = joblib.load("reports/xgb_model.joblib")
    df = df.copy()
    df["xgb_score"] = xgb_model.predict_proba(df[FEATURES])[:, 1]
    df["risk_band"] = pd.cut(
        df["xgb_score"], bins=[-0.01, 0.1, 0.3, 1.01],
        labels=["low risk", "medium risk", "high risk"],
    ).astype(str)

    try:
        test_pred = pd.read_csv(TEST_PRED_PATH)
        test_ids = set(test_pred["applicant_id"])
        df["data_split"] = np.where(df["applicant_id"].isin(test_ids), "test", "train")
    except (FileNotFoundError, KeyError):
        df["data_split"] = "unknown"
    return df


def export_fact_table(df: pd.DataFrame):
    cols = [
        "applicant_id", "default_flag", "default_label", "age", "age_bracket",
        "monthly_income", "income_quintile", "revolving_utilization", "utilization_bucket",
        "debt_ratio", "open_credit_lines", "real_estate_loans", "dependents",
        "late_30_59_count", "late_60_89_count", "late_90_plus_count", "delinquency_history_group",
        "xgb_score", "risk_band", "data_split",
    ]
    out = df.reset_index().rename(columns={"index": "applicant_id"}) if "applicant_id" not in df.columns else df
    out = out[[c for c in cols if c in out.columns]]
    out.to_csv(f"{OUT_DIR}/applicants_fact_table.csv", index=False)
    print(f"wrote {OUT_DIR}/applicants_fact_table.csv  ({len(out):,} rows, {len(out.columns)} columns)")


def export_summary_tables(df: pd.DataFrame):
    # 1. Default rate by age bracket
    t1 = (
        df.groupby("age_bracket")["default_flag"]
        .agg(n_applicants="count", n_defaults="sum")
        .assign(default_rate_pct=lambda x: round(100 * x["n_defaults"] / x["n_applicants"], 2))
        .reindex(["18-29", "30-39", "40-49", "50-59", "60-69", "70+"])
        .reset_index()
    )
    t1.to_csv(f"{OUT_DIR}/summary_default_rate_by_age.csv", index=False)

    # 2. Default rate by income quintile
    t2 = (
        df.groupby("income_quintile")["default_flag"]
        .agg(n_applicants="count", n_defaults="sum")
        .assign(default_rate_pct=lambda x: round(100 * x["n_defaults"] / x["n_applicants"], 2))
        .reindex(["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"])
        .reset_index()
    )
    t2.to_csv(f"{OUT_DIR}/summary_default_rate_by_income.csv", index=False)

    # 3. Risk segments: age bracket x utilization bucket, ranked
    t3 = (
        df.groupby(["age_bracket", "utilization_bucket"])["default_flag"]
        .agg(n_applicants="count", n_defaults="sum")
        .reset_index()
    )
    t3 = t3[t3["n_applicants"] >= 500].copy()
    t3["default_rate_pct"] = round(100 * t3["n_defaults"] / t3["n_applicants"], 2)
    t3["risk_rank"] = t3["default_rate_pct"].rank(ascending=False, method="min").astype(int)
    t3 = t3.sort_values("risk_rank")
    t3.to_csv(f"{OUT_DIR}/summary_risk_segments_age_utilization.csv", index=False)

    # 4. Delinquency history vs default
    t4 = (
        df.groupby("delinquency_history_group")["default_flag"]
        .agg(n_applicants="count", n_defaults="sum")
        .assign(default_rate_pct=lambda x: round(100 * x["n_defaults"] / x["n_applicants"], 2))
        .reset_index()
    )
    portfolio_rate = df["default_flag"].mean() * 100
    t4["lift_vs_portfolio_avg"] = round(t4["default_rate_pct"] / portfolio_rate, 2)
    t4 = t4.sort_values("default_rate_pct", ascending=False)
    t4.to_csv(f"{OUT_DIR}/summary_default_rate_by_delinquency_history.csv", index=False)

    # 5. Portfolio KPIs -- single-row table for Power BI Card visuals
    t5 = pd.DataFrame([{
        "total_applicants": len(df),
        "total_defaults": int(df["default_flag"].sum()),
        "portfolio_default_rate_pct": round(df["default_flag"].mean() * 100, 2),
        "avg_applicant_age": round(df["age"].mean(), 1),
        "avg_monthly_income": round(df["monthly_income"].mean(), 0),
        "avg_revolving_utilization": round(df["revolving_utilization"].mean(), 3),
    }])
    t5.to_csv(f"{OUT_DIR}/summary_portfolio_kpis.csv", index=False)

    print(f"wrote 5 summary CSVs to {OUT_DIR}/")


def export_model_and_shap_tables():
    # Long format (model, metric, value) -- ideal for a Power BI clustered
    # bar/matrix visual with model as legend and metric on the axis.
    perf = json.loads(open("reports/model_performance.json").read())
    rows = []
    for model_name, metrics in perf.items():
        for metric_name, value in metrics.items():
            rows.append({"model": model_name, "metric": metric_name, "value": value})
    pd.DataFrame(rows).to_csv(f"{OUT_DIR}/summary_model_performance.csv", index=False)

    shap_df = pd.read_csv("reports/shap_feature_importance.csv")
    shap_df.to_csv(f"{OUT_DIR}/summary_shap_feature_importance.csv", index=False)

    print(f"wrote summary_model_performance.csv and summary_shap_feature_importance.csv to {OUT_DIR}/")


def main():
    df = pd.read_csv(DATA_PATH)
    if "applicant_id" not in df.columns:
        df = df.reset_index().rename(columns={"index": "applicant_id"})
    df = add_dimension_columns(df)
    df = score_full_population(df)

    export_fact_table(df)
    export_summary_tables(df)
    export_model_and_shap_tables()


if __name__ == "__main__":
    main()
