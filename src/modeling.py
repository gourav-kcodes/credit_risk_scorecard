"""
modeling.py
------------
Trains two models on the cleaned credit data and compares them the way a
bank risk team actually would:

1. Logistic Regression on WOE-transformed features -- the industry-
   standard interpretable "scorecard" model. Coefficients on WOE values
   are directly convertible to point scores, and the model is fully
   auditable, which matters in a regulated lending context.

2. XGBoost on raw (non-WOE) features -- a stronger black-box benchmark,
   to quantify exactly how much predictive power is being traded away
   for interpretability.

Evaluation uses the three metrics actually used in credit scoring, not
just accuracy (which is close to meaningless on a ~93/7 imbalanced
target -- a model that always predicts "no default" already scores 93%):
    - AUC-ROC
    - Gini coefficient (= 2*AUC - 1, the conventional scorecard metric)
    - KS statistic (max separation between cumulative good/bad distributions)
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
import xgboost as xgb

from woe_scorecard import add_woe_features

FEATURES = [
    "revolving_utilization", "age", "late_30_59_count", "debt_ratio",
    "monthly_income", "open_credit_lines", "late_90_plus_count",
    "real_estate_loans", "late_60_89_count", "dependents",
]
TARGET = "default_flag"


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Kolmogorov-Smirnov statistic: max distance between the cumulative
    distribution of scores for goods vs bads. The standard scorecard
    discrimination metric alongside AUC."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(np.abs(tpr - fpr)))


def gini_from_auc(auc: float) -> float:
    return 2 * auc - 1


def main():
    df = pd.read_csv("data/processed/credit_clean.csv")

    train_df, test_df = train_test_split(
        df, test_size=0.25, random_state=42, stratify=df[TARGET]
    )

    # ---- Model 1: Logistic Regression scorecard on WOE features ----
    train_woe, woe_maps = add_woe_features(train_df, FEATURES, TARGET)
    woe_cols = [f"{f}_woe" for f in FEATURES]

    # Apply the *training-set-fitted* WOE bins to the test set -- this is
    # the step that's easy to get wrong (refitting WOE on test data would
    # leak label information). Each test row is mapped into the bin edges
    # learned from training data only, then assigned that bin's WOE value.
    test_woe = test_df.copy()
    for f in FEATURES:
        edges = woe_maps[f]["edges"]
        lookup = woe_maps[f]["lookup"]
        binned = pd.cut(test_df[f], bins=edges, include_lowest=True)
        test_woe[f"{f}_woe"] = binned.astype(str).map(lookup)
        # Any test value falling outside the training bin range (rare,
        # at the extreme tails) gets the nearest bin's WOE as a fallback.
        if test_woe[f"{f}_woe"].isna().any():
            fallback = list(lookup.values())[0]
            test_woe[f"{f}_woe"] = test_woe[f"{f}_woe"].fillna(fallback)

    logreg = LogisticRegression(max_iter=1000)
    logreg.fit(train_woe[woe_cols], train_woe[TARGET])
    logreg_test_scores = logreg.predict_proba(test_woe[woe_cols])[:, 1]

    # ---- Model 2: XGBoost on raw features ----
    xgb_model = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        eval_metric="auc", random_state=42,
        scale_pos_weight=(train_df[TARGET] == 0).sum() / (train_df[TARGET] == 1).sum(),
    )
    xgb_model.fit(train_df[FEATURES], train_df[TARGET])
    xgb_test_scores = xgb_model.predict_proba(test_df[FEATURES])[:, 1]

    # ---- Evaluation ----
    results = {}
    for name, y_score in [("logistic_regression_woe", logreg_test_scores),
                           ("xgboost", xgb_test_scores)]:
        auc = roc_auc_score(test_df[TARGET], y_score)
        results[name] = {
            "auc_roc": round(auc, 4),
            "gini": round(gini_from_auc(auc), 4),
            "ks_statistic": round(ks_statistic(test_df[TARGET].values, y_score), 4),
        }

    print(json.dumps(results, indent=2))

    with open("reports/model_performance.json", "w") as f:
        json.dump(results, f, indent=2)

    # Save logistic regression coefficients -- the actual interpretable
    # "scorecard" output a risk team would review.
    coef_df = pd.DataFrame({
        "feature": woe_cols,
        "coefficient": logreg.coef_[0],
    }).sort_values("coefficient", ascending=False)
    coef_df.to_csv("reports/logistic_scorecard_coefficients.csv", index=False)
    print("\nLogistic regression scorecard coefficients (on WOE features):")
    print(coef_df.to_string(index=False))

    # Save XGBoost feature importance for comparison.
    importance_df = pd.DataFrame({
        "feature": FEATURES,
        "importance": xgb_model.feature_importances_,
    }).sort_values("importance", ascending=False)
    importance_df.to_csv("reports/xgboost_feature_importance.csv", index=False)

    # Persist test-set predictions for the dashboard / SHAP step.
    test_out = test_df.copy()
    test_out["logreg_score"] = logreg_test_scores
    test_out["xgb_score"] = xgb_test_scores
    test_out.to_csv("data/processed/test_predictions.csv", index=False)

    import joblib
    joblib.dump(xgb_model, "reports/xgb_model.joblib")
    joblib.dump(logreg, "reports/logreg_model.joblib")
    with open("reports/woe_maps.json", "w") as f:
        json.dump({k: {"edges": v["edges"].tolist(), "lookup": v["lookup"]} for k, v in woe_maps.items()}, f, indent=2)


if __name__ == "__main__":
    main()
