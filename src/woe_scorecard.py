"""
woe_scorecard.py
-----------------
Weight of Evidence (WOE) / Information Value (IV) binning — the standard
feature-engineering technique used to build interpretable credit
scorecards at banks, as an alternative/companion to raw features fed
into a black-box model.

WOE for bin i:   WOE_i = ln( (% of good in bin i) / (% of bad in bin i) )
IV for a feature: sum over bins of (% good_i - % bad_i) * WOE_i

IV is interpreted by the conventional banking-industry rule of thumb:
    < 0.02            : not useful for prediction
    0.02 - 0.1         : weak predictor
    0.1  - 0.3         : medium predictor
    0.3  - 0.5         : strong predictor
    > 0.5              : suspiciously strong -- check for leakage
"""
import numpy as np
import pandas as pd

GOOD = 0   # default_flag == 0  -> "good" (repaid)
BAD = 1    # default_flag == 1  -> "bad"  (defaulted)


def _woe_iv_table(df: pd.DataFrame, feature: str, target: str, bins: pd.Series) -> pd.DataFrame:
    """Given a binned feature (categorical/interval Series), compute WOE and IV per bin."""
    tmp = pd.DataFrame({"bin": bins, "target": df[target]})
    grouped = tmp.groupby("bin", observed=True)["target"].agg(
        n_total="count", n_bad="sum"
    )
    grouped["n_good"] = grouped["n_total"] - grouped["n_bad"]

    total_good = grouped["n_good"].sum()
    total_bad = grouped["n_bad"].sum()

    # Laplace-style smoothing (+0.5) so bins with zero bads/goods don't
    # produce -inf / +inf WOE.
    grouped["pct_good"] = (grouped["n_good"] + 0.5) / (total_good + 0.5 * len(grouped))
    grouped["pct_bad"] = (grouped["n_bad"] + 0.5) / (total_bad + 0.5 * len(grouped))
    grouped["woe"] = np.log(grouped["pct_good"] / grouped["pct_bad"])
    grouped["iv_contribution"] = (grouped["pct_good"] - grouped["pct_bad"]) * grouped["woe"]
    grouped["feature"] = feature
    return grouped.reset_index()


# Several features in this dataset are heavily zero-inflated counts
# (e.g. 94-95% of applicants have 0 prior 60-89/90+ day late payments).
# Quantile binning collapses to a single bin in that case -- every quantile
# boundary lands on the same repeated value -- which trivially produces
# IV = 0 and would make a genuinely strong predictor look useless. Real
# scorecards handle this with manual, business-driven bins instead of pure
# quantile bins for this kind of skewed count variable. The features below
# get explicit bin edges; everything else still uses quantile binning.
CUSTOM_BIN_EDGES = {
    "late_30_59_count": [-np.inf, 0, 1, 2, np.inf],
    "late_60_89_count": [-np.inf, 0, 1, np.inf],
    "late_90_plus_count": [-np.inf, 0, 1, 2, np.inf],
    "real_estate_loans": [-np.inf, 0, 1, 2, np.inf],
    "dependents": [-np.inf, 0, 1, 2, np.inf],
}


def woe_bin_numeric(df: pd.DataFrame, feature: str, target: str, n_bins: int = 10) -> pd.DataFrame:
    """Bin a numeric feature, then compute its WOE/IV table. Uses manual
    bin edges for known skewed count features, quantile bins otherwise."""
    if feature in CUSTOM_BIN_EDGES:
        bins = pd.cut(df[feature], bins=CUSTOM_BIN_EDGES[feature])
    else:
        try:
            bins = pd.qcut(df[feature], q=n_bins, duplicates="drop")
        except ValueError:
            bins = pd.qcut(df[feature].rank(method="first"), q=n_bins, duplicates="drop")
        # Quantile binning can still collapse to one bin for a skewed
        # feature we haven't explicitly classified above -- fall back to
        # a rank-based split rather than silently reporting IV = 0.
        if bins.nunique() <= 1:
            bins = pd.qcut(df[feature].rank(method="first"), q=n_bins, duplicates="drop")
    return _woe_iv_table(df, feature, target, bins)


def information_value_summary(df: pd.DataFrame, features: list, target: str = "default_flag") -> pd.DataFrame:
    """Rank features by total Information Value -- the scorecard equivalent
    of a feature-importance ranking, computed before any model is trained."""
    rows = []
    for f in features:
        table = woe_bin_numeric(df, f, target)
        rows.append({"feature": f, "information_value": table["iv_contribution"].sum(), "n_bins": len(table)})
    iv_df = pd.DataFrame(rows).sort_values("information_value", ascending=False).reset_index(drop=True)
    iv_df["strength"] = pd.cut(
        iv_df["information_value"],
        bins=[-np.inf, 0.02, 0.1, 0.3, 0.5, np.inf],
        labels=["not useful", "weak", "medium", "strong", "check for leakage"],
    )
    return iv_df


def add_woe_features(df: pd.DataFrame, features: list, target: str = "default_flag", n_bins: int = 10):
    """Replace each numeric feature with its WOE-transformed value, fit on
    this dataframe. Returns the transformed dataframe and a dict of bin
    edges + WOE lookup needed to apply the same transform to new data."""
    df_out = df.copy()
    woe_maps = {}
    for f in features:
        if f in CUSTOM_BIN_EDGES:
            edges = np.array(CUSTOM_BIN_EDGES[f])
            binned = pd.cut(df[f], bins=edges)
        else:
            try:
                binned, edges = pd.qcut(df[f], q=n_bins, duplicates="drop", retbins=True)
            except ValueError:
                binned, edges = pd.qcut(df[f].rank(method="first"), q=n_bins, duplicates="drop", retbins=True)
        table = _woe_iv_table(df, f, target, binned)
        woe_lookup = dict(zip(table["bin"].astype(str), table["woe"]))
        df_out[f"{f}_woe"] = binned.astype(str).map(woe_lookup)
        woe_maps[f] = {"edges": edges, "lookup": woe_lookup}
    return df_out, woe_maps


if __name__ == "__main__":
    df = pd.read_csv("data/processed/credit_clean.csv")
    features = [
        "revolving_utilization", "age", "late_30_59_count", "debt_ratio",
        "monthly_income", "open_credit_lines", "late_90_plus_count",
        "real_estate_loans", "late_60_89_count", "dependents",
    ]
    iv_summary = information_value_summary(df, features)
    print(iv_summary.to_string(index=False))
    iv_summary.to_csv("reports/information_value_ranking.csv", index=False)
