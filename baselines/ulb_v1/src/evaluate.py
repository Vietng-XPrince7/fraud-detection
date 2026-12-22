"""
Evaluation: PR-AUC, threshold tuning trên VALIDATION, báo cáo trên TEST, business cost.

Chạy: python src/evaluate.py
Yêu cầu: đã chạy train.py trước (cần models/builder.joblib, xgb_model.joblib, lr_model.joblib, meta.json)
Output: reports/results.json, models/thresholds.json (predict.py đọc file này)

Khác bản cũ: threshold được chọn trên validation rồi áp nguyên sang test.
Chọn threshold và báo cost trên cùng 1 tập sẽ cho con số lạc quan.
Cột "oracle" (threshold tốt nhất NẾU biết trước test) chỉ để tham chiếu mức lạc quan đó.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

from data import load_data, time_split, split_xy

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_PATH = os.path.join(BASE_DIR, "reports", "results.json")
THRESHOLDS_PATH = os.path.join(MODEL_DIR, "thresholds.json")

# Business cost giả định - CHỈNH LẠI theo số liệu thực tế của công ty bạn.
# COST_FN: chi phí khi bỏ lọt 1 giao dịch fraud (mất tiền thật)
# COST_FP: chi phí khi block nhầm 1 giao dịch hợp lệ (mất khách hàng / friction)
COST_FN = 120
COST_FP = 8

# auto_block: threshold thấp nhất (> review) mà precision trên validation >= mục tiêu
AUTO_BLOCK_TARGET_PRECISION = 0.95
AUTO_BLOCK_MIN_FLAGGED = 5  # cần đủ mẫu bị flag để ước lượng precision không phải nhiễu


def load_artifacts():
    builder = joblib.load(os.path.join(MODEL_DIR, "builder.joblib"))
    models = {
        "xgboost": joblib.load(os.path.join(MODEL_DIR, "xgb_model.joblib")),
        "logistic_regression": joblib.load(os.path.join(MODEL_DIR, "lr_model.joblib")),
    }
    with open(os.path.join(MODEL_DIR, "meta.json")) as f:
        meta = json.load(f)
    return builder, models, meta


def compute_business_cost(y_true, y_proba, threshold, cost_fn=COST_FN, cost_fp=COST_FP):
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    return {
        "Threshold": float(threshold),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "Total_Cost": int(fn * cost_fn + fp * cost_fp),
    }


def threshold_sweep(y_true, y_proba, thresholds=None):
    if thresholds is None:
        thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)
    return pd.DataFrame([compute_business_cost(y_true, y_proba, t) for t in thresholds])


def best_threshold(sweep: pd.DataFrame) -> float:
    """Threshold cost thấp nhất; nếu nhiều threshold hoà, lấy trung vị cho ổn định."""
    tied = sweep.loc[sweep["Total_Cost"] == sweep["Total_Cost"].min(), "Threshold"]
    return float(round(tied.median(), 4))


def pick_auto_block(y_val, p_val, review_threshold):
    """Threshold thấp nhất > review với precision(validation) >= mục tiêu; None nếu không có."""
    y_val, p_val = np.asarray(y_val), np.asarray(p_val)
    for t in np.round(np.arange(review_threshold + 0.01, 1.0, 0.01), 2):
        pred = p_val >= t
        if pred.sum() < AUTO_BLOCK_MIN_FLAGGED:
            break  # threshold càng cao càng ít mẫu -> không còn ước lượng đáng tin
        if precision_score(y_val, pred.astype(int), zero_division=0) >= AUTO_BLOCK_TARGET_PRECISION:
            return float(t)
    return None


def bootstrap_pr_auc(y, p, n_boot=200, seed=42):
    """Khoảng 95% của PR-AUC bằng bootstrap - test chỉ có vài chục fraud nên rất nhiễu."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        vals.append(average_precision_score(y[idx], p[idx]))
    if not vals:
        return [float("nan"), float("nan")]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def evaluate_model(model, X_val, y_val, X_test, y_test):
    p_val = model.predict_proba(X_val)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]

    # Threshold chọn trên VALIDATION
    sweep_val = threshold_sweep(y_val, p_val)
    review_thr = best_threshold(sweep_val)
    auto_block_thr = pick_auto_block(y_val, p_val, review_thr)

    # Áp sang TEST
    at_optimal = compute_business_cost(y_test, p_test, review_thr)
    at_default = compute_business_cost(y_test, p_test, 0.5)
    sweep_test = threshold_sweep(y_test, p_test)
    oracle = sweep_test.loc[sweep_test["Total_Cost"].idxmin()]

    return {
        "pr_auc_val": float(average_precision_score(y_val, p_val)),
        "pr_auc_test": float(average_precision_score(y_test, p_test)),
        "pr_auc_test_ci95": bootstrap_pr_auc(y_test, p_test),
        "review_threshold": review_thr,
        "auto_block_threshold": auto_block_thr,
        "no_model_cost": int((np.asarray(y_test) == 1).sum()) * COST_FN,
        "test_at_val_optimal": at_optimal,
        "test_at_default_0.5": at_default,
        "test_oracle_cost": int(oracle["Total_Cost"]),
        "test_oracle_threshold": float(oracle["Threshold"]),
        "cost_sweep_val": sweep_val.to_dict(orient="records"),
    }


def print_summary(name, r):
    opt, dflt = r["test_at_val_optimal"], r["test_at_default_0.5"]
    lo, hi = r["pr_auc_test_ci95"]
    print("\n" + "=" * 64)
    print(f"{name.upper()} - BUSINESS IMPACT (TEST set)")
    print("=" * 64)
    print(f"PR-AUC val / test:          {r['pr_auc_val']:.4f} / {r['pr_auc_test']:.4f}  (95% CI test: {lo:.3f}-{hi:.3f})")
    print(f"Review threshold (từ val):  {r['review_threshold']:.2f}   | auto-block: {r['auto_block_threshold']}")
    print(f"No model (baseline):        ${r['no_model_cost']:>10,.0f}")
    print(f"Default threshold (0.5):    ${dflt['Total_Cost']:>10,.0f}")
    print(f"Val-optimal threshold:      ${opt['Total_Cost']:>10,.0f}   "
          f"(P={opt['Precision']:.3f}, R={opt['Recall']:.3f})")
    print(f"Oracle (nhìn trộm test):    ${r['test_oracle_cost']:>10,.0f}   <- chỉ để tham chiếu")
    print(f"Savings vs no model:        ${r['no_model_cost'] - opt['Total_Cost']:>10,.0f}")
    print(f"Savings vs default:         ${dflt['Total_Cost'] - opt['Total_Cost']:>10,.0f}")


def main():
    builder, models, meta = load_artifacts()

    # Tái tạo đúng split của train.py (deterministic)
    df = load_data(use_sample=meta["use_sample"])
    _, val_df, test_df = time_split(df)
    X_val_raw, y_val = split_xy(val_df)
    X_test_raw, y_test = split_xy(test_df)
    if y_test.sum() == 0:
        raise ValueError("Test set không có fraud nào - cần data lớn hơn (hoặc dùng data thật).")
    X_val, X_test = builder.transform(X_val_raw), builder.transform(X_test_raw)

    results = {
        "cost_assumptions": {"COST_FN": COST_FN, "COST_FP": COST_FP},
        "split": {k: meta[k] for k in ("n_train", "n_val", "n_test")},
        "use_time_features": meta["use_time_features"],
        "models": {},
    }
    for name, model in models.items():
        results["models"][name] = evaluate_model(model, X_val, y_val, X_test, y_test)
        print_summary(name, results["models"][name])

    # predict.py đọc thresholds của model chính (XGBoost)
    xgb_res = results["models"]["xgboost"]
    with open(THRESHOLDS_PATH, "w") as f:
        json.dump({"review": xgb_res["review_threshold"],
                   "auto_block": xgb_res["auto_block_threshold"]}, f, indent=2)

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[evaluate] Saved full results to {REPORT_PATH} and thresholds to {THRESHOLDS_PATH}")


if __name__ == "__main__":
    main()
