"""
shap_analysis.py
------------------
SHAP (SHapley Additive exPlanations) values for the XGBoost model.

Why this matters for a credit risk project specifically: regulated
lenders can't deploy a model they can't explain to a regulator or to a
declined applicant. SHAP doesn't make XGBoost as interpretable as the
logistic scorecard, but it does let you answer "why was this specific
applicant scored as high risk?" -- which the scorecard's WOE coefficients
already answer more directly, but XGBoost can't otherwise answer at all.
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap

from modeling import FEATURES, TARGET


def main():
    model = joblib.load("reports/xgb_model.joblib")
    test_df = pd.read_csv("data/processed/test_predictions.csv")

    # SHAP on a sample of the test set -- full test set works but a
    # representative sample is plenty for the global summary plot and
    # keeps this fast to re-run.
    sample = test_df.sample(n=5000, random_state=42)
    X_sample = sample[FEATURES]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    plt.figure()
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.tight_layout()
    plt.savefig("reports/figures/shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved reports/figures/shap_summary.png")

    # Mean absolute SHAP value per feature -- a single ranked table,
    # easy to drop straight into the README or a dashboard tile.
    mean_abs_shap = pd.DataFrame({
        "feature": FEATURES,
        "mean_abs_shap": abs(shap_values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    mean_abs_shap.to_csv("reports/shap_feature_importance.csv", index=False)
    print(mean_abs_shap.to_string(index=False))

    # One concrete example: the single highest-scored ("riskiest")
    # applicant in the sample, with a force-plot-style waterfall showing
    # exactly which features pushed their score up.
    riskiest_idx = sample["xgb_score"].idxmax()
    row_pos = sample.index.get_loc(riskiest_idx)
    plt.figure()
    shap.plots.waterfall(
        shap.Explanation(
            values=shap_values[row_pos],
            base_values=explainer.expected_value,
            data=X_sample.iloc[row_pos].values,
            feature_names=FEATURES,
        ),
        show=False,
    )
    plt.tight_layout()
    plt.savefig("reports/figures/shap_waterfall_highest_risk_applicant.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved reports/figures/shap_waterfall_highest_risk_applicant.png")


if __name__ == "__main__":
    main()
