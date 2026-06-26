"""
Sanity tests for the credit risk scorecard pipeline.

These aren't exhaustive unit tests of every function -- they're the
checks that would actually catch a broken pipeline: does cleaning remove
the known bad rows, does the WOE ranking surface the features we know
(from the SQL analysis) are predictive, and does each model clear a
sane performance floor on held-out data.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_cleaning import load_raw, clean  # noqa: E402
from woe_scorecard import information_value_summary, woe_bin_numeric  # noqa: E402


@pytest.fixture(scope="module")
def raw_df():
    return load_raw(str(Path(__file__).resolve().parents[1] / "data/raw/cs-training.csv"))


@pytest.fixture(scope="module")
def clean_df(raw_df):
    return clean(raw_df)


def test_clean_removes_duplicates(clean_df):
    assert clean_df.duplicated().sum() == 0


def test_clean_removes_zero_age(clean_df):
    assert (clean_df["age"] == 0).sum() == 0


def test_clean_has_no_missing_values(clean_df):
    assert clean_df.isna().sum().sum() == 0


def test_clean_caps_sentinel_late_payment_values(clean_df):
    # No row should still contain the 96/98 sentinel after cleaning.
    for col in ["late_30_59_count", "late_60_89_count", "late_90_plus_count"]:
        assert clean_df[col].isin([96, 98]).sum() == 0


def test_clean_does_not_drop_more_than_expected(raw_df, clean_df):
    # We know from the analysis exactly 610 rows should be dropped
    # (609 duplicates + 1 age==0 record). A future change to this
    # threshold should be a deliberate decision, not a silent drift.
    dropped = len(raw_df) - len(clean_df)
    assert dropped == 610


def test_woe_increasing_risk_with_utilization(clean_df):
    # Higher revolving utilization should correspond to monotonically
    # *decreasing* WOE (more bad / fewer good) in at least the top vs
    # bottom bin -- this is the basic sanity check that WOE direction
    # makes business sense, not just that a number was produced.
    table = woe_bin_numeric(clean_df, "revolving_utilization", "default_flag")
    table = table.sort_values("bin")
    assert table["woe"].iloc[0] > table["woe"].iloc[-1]


def test_known_strong_predictors_rank_highly(clean_df):
    features = [
        "revolving_utilization", "age", "late_30_59_count", "debt_ratio",
        "monthly_income", "open_credit_lines", "late_90_plus_count",
        "real_estate_loans", "late_60_89_count", "dependents",
    ]
    iv_summary = information_value_summary(clean_df, features)
    top_3 = set(iv_summary.head(3)["feature"])
    # From the SQL + WOE analysis: these are the dataset's strongest
    # signals. If a future change to binning logic knocks all three out
    # of the top 3, that's worth a human looking at.
    expected_strong = {"revolving_utilization", "late_30_59_count", "late_90_plus_count"}
    assert len(top_3 & expected_strong) >= 2


def test_model_performance_clears_baseline():
    import json
    perf_path = Path(__file__).resolve().parents[1] / "reports/model_performance.json"
    if not perf_path.exists():
        pytest.skip("Run src/modeling.py first to generate reports/model_performance.json")
    perf = json.loads(perf_path.read_text())
    # A naive "always predict no-default" baseline scores AUC = 0.5.
    # Both models should comfortably beat that, and beat the conventional
    # "acceptable" scorecard floor of AUC >= 0.70.
    for model_name, metrics in perf.items():
        assert metrics["auc_roc"] > 0.70, f"{model_name} AUC below acceptable floor"
        assert metrics["ks_statistic"] > 0.20, f"{model_name} KS below acceptable floor"


def test_powerbi_fact_table_matches_clean_data(clean_df):
    fact_path = Path(__file__).resolve().parents[1] / "powerbi/applicants_fact_table.csv"
    if not fact_path.exists():
        pytest.skip("Run src/export_powerbi_tables.py first to generate powerbi/applicants_fact_table.csv")
    fact = pd.read_csv(fact_path)
    # Same population, no rows gained or lost in the export step, and no
    # nulls introduced by the dimension-binning logic.
    assert len(fact) == len(clean_df)
    assert fact.isna().sum().sum() == 0
    assert abs(fact["default_flag"].mean() - clean_df["default_flag"].mean()) < 1e-9


def test_powerbi_summary_kpis_match_fact_table():
    kpi_path = Path(__file__).resolve().parents[1] / "powerbi/summary_portfolio_kpis.csv"
    fact_path = Path(__file__).resolve().parents[1] / "powerbi/applicants_fact_table.csv"
    if not (kpi_path.exists() and fact_path.exists()):
        pytest.skip("Run src/export_powerbi_tables.py first")
    kpis = pd.read_csv(kpi_path).iloc[0]
    fact = pd.read_csv(fact_path)
    assert kpis["total_applicants"] == len(fact)
    assert kpis["total_defaults"] == fact["default_flag"].sum()
