"""Global SHAP plots for the URL XGBoost model.   Run: python -m src.explain
(For SMS the LogReg coefficients are directly interpretable; see app/ml.py.)"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap

from src.features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]


def main():
    pipe = joblib.load(ROOT / "models" / "url_xgboost.joblib")
    te = pd.read_csv(ROOT / "data" / "url_test.csv").sample(2000, random_state=0)
    X = pd.DataFrame(pipe.named_steps["feat"].transform(te.url.values), columns=FEATURE_NAMES)
    sv = shap.TreeExplainer(pipe.named_steps["clf"])(X)
    shap.summary_plot(sv, X, show=False)
    plt.tight_layout()
    plt.savefig(ROOT / "results" / "shap_url_summary.png", dpi=150)
    plt.figure()
    shap.plots.bar(sv, show=False)
    plt.tight_layout()
    plt.savefig(ROOT / "results" / "shap_url_bar.png", dpi=150)
    print("saved SHAP plots to results/")


if __name__ == "__main__":
    main()
