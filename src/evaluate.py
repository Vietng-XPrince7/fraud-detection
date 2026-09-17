"""
Evaluation: PR-AUC, threshold tuning, business cost analysis.

Chạy: python src/evaluate.py
Yêu cầu: đã chạy train.py trước (cần models/xgb_model.joblib, models/X_test_scaled.csv, ...)
Output: reports/results.json + in ra business impact summary
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
)

MODEL_DIR = "models"
REPORT_PATH = "reports/results.json"

# Business cost giả định — CHỈNH LẠI theo số liệu thực tế của công ty bạn.
# COST_FN: chi phí khi bỏ lọt 1 giao dịch fraud (mất tiền thật)
# COST_FP: chi phí khi block nhầm 1 giao dịch hợp lệ (mất khách hàng / friction)
COST_FN = 120
COST_FP = 8


def load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "xgb_model.joblib"))
    X_test = pd.read_csv(os.path.join(MODEL_DIR, "X_test_scaled.csv"))
    y_test = pd.read_csv(os.path.join(MODEL_DIR, "y_test.csv")).iloc[:, 0]
    return model, X_test, y_test


def compute_business_cost(y_true, y_proba, threshold, cost_fn=COST_FN, cost_fp=COST_FP):
    y_pred = (y_proba >= threshold).astype(int)
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    total_cost = fn * cost_fn + fp * cost_fp
    return {
        "Threshold": threshold,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Total_Cost": total_cost,
    }


def threshold_sweep(y_true, y_proba, thresholds=None):
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.05)
    rows = [compute_business_cost(y_true, y_proba, t) for t in thresholds]
    return pd.DataFrame(rows)


def main():
    model, X_test, y_test = load_artifacts()
    y_proba = model.predict_proba(X_test)[:, 1]

    pr_auc = average_precision_score(y_test, y_proba)
    print(f"[evaluate] PR-AUC: {pr_auc:.4f}")

    cost_df = threshold_sweep(y_test, y_proba)
    optimal_idx = cost_df["Total_Cost"].idxmin()
    optimal_row = cost_df.loc[optimal_idx]
    optimal_threshold = optimal_row["Threshold"]

    print("\n[evaluate] === Cost theo từng threshold ===")
    print(cost_df.to_string(index=False))

    no_model_cost = int((y_test == 1).sum()) * COST_FN
    default_row = compute_business_cost(y_test, y_proba, 0.5)

    print("\n" + "=" * 60)
    print("BUSINESS IMPACT SUMMARY")
    print("=" * 60)
    print(f"No model (baseline):        ${no_model_cost:>10,.0f}")
    print(f"Default threshold (0.5):    ${default_row['Total_Cost']:>10,.0f}")
    print(f"Optimal threshold ({optimal_threshold:.2f}):   ${optimal_row['Total_Cost']:>10,.0f}")
    print(f"Savings vs no model:        ${no_model_cost - optimal_row['Total_Cost']:>10,.0f}")
    print(f"Savings vs default:         ${default_row['Total_Cost'] - optimal_row['Total_Cost']:>10,.0f}")
    print("=" * 60)

    os.makedirs("reports", exist_ok=True)
    results = {
        "pr_auc": pr_auc,
        "optimal_threshold": float(optimal_threshold),
        "cost_sweep": cost_df.to_dict(orient="records"),
        "no_model_cost": no_model_cost,
        "default_threshold_cost": float(default_row["Total_Cost"]),
        "optimal_threshold_cost": float(optimal_row["Total_Cost"]),
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[evaluate] Saved full results to {REPORT_PATH}")


if __name__ == "__main__":
    main()
