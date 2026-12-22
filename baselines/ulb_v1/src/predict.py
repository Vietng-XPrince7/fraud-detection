"""
Decision system + inference cho 1 giao dịch mới.

Thresholds được đọc từ models/thresholds.json do evaluate.py ghi ra
(review = threshold tối ưu cost trên validation; auto_block = threshold thấp nhất
đạt precision mục tiêu trên validation). Không còn hard-code số từ một lần chạy cũ.
Nếu không tìm thấy file (chưa chạy evaluate.py) thì dùng DEFAULT_THRESHOLDS làm điểm khởi đầu.
auto_block = None nghĩa là không có threshold nào đủ tin cậy -> KHÔNG tự động chặn,
mọi ca từ review trở lên đều đi qua manual review.
"""

import json
import os
import sys
import warnings

import joblib
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

BASE_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))
MODEL_DIR = os.path.join(BASE_DIR, "models")
THRESHOLDS_PATH = os.path.join(MODEL_DIR, "thresholds.json")

DEFAULT_THRESHOLDS = {"auto_block": 0.90, "review": 0.35}  # chỉ là ví dụ khởi đầu


def load_thresholds() -> dict:
    if os.path.exists(THRESHOLDS_PATH):
        with open(THRESHOLDS_PATH) as f:
            return json.load(f)
    warnings.warn(f"Không thấy {THRESHOLDS_PATH} - dùng DEFAULT_THRESHOLDS. Hãy chạy evaluate.py.")
    return dict(DEFAULT_THRESHOLDS)


def make_decision(fraud_score: float, thresholds: dict = None) -> dict:
    thresholds = thresholds or load_thresholds()
    auto_block = thresholds.get("auto_block")  # có thể None
    if auto_block is not None and fraud_score >= auto_block:
        return {"action": "BLOCK", "reason": "High fraud probability", "score": fraud_score, "confidence": "HIGH"}
    elif fraud_score >= thresholds["review"]:
        return {"action": "REVIEW", "reason": "Moderate fraud probability - requires manual check",
                "score": fraud_score, "confidence": "MEDIUM"}
    else:
        return {"action": "APPROVE", "reason": "Low fraud probability", "score": fraud_score, "confidence": "HIGH"}


def load_model_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "xgb_model.joblib"))
    builder = joblib.load(os.path.join(MODEL_DIR, "builder.joblib"))  # cần `features` importable
    return model, builder


def predict_transaction(transaction_dict: dict, model, builder, thresholds=None) -> dict:
    """End-to-end prediction cho 1 giao dịch mới (dict với Time, Amount, V1..V28)."""
    X = builder.transform(pd.DataFrame([transaction_dict]))
    fraud_score = float(model.predict_proba(X)[:, 1][0])
    result = make_decision(fraud_score, thresholds)
    result["transaction"] = transaction_dict
    return result


if __name__ == "__main__":
    model, builder = load_model_artifacts()
    sample_transaction = {
        "Time": 50000, "Amount": 150.0,
        **{f"V{i}": 0.0 for i in range(1, 29)},  # thay bằng giá trị thật khi test
    }
    print(predict_transaction(sample_transaction, model, builder))
