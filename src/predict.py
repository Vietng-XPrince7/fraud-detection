"""
Decision system + inference cho 1 giao dịch mới.

Thresholds mặc định (auto_block=0.85, review=0.35) chỉ là ví dụ khởi điểm —
sau khi chạy evaluate.py, hãy thay `review` bằng optimal_threshold thực tế
tìm được từ cost analysis, và chọn auto_block cao hơn dựa trên khẩu vị rủi ro.
"""

import joblib
import pandas as pd

from features import build_features, SCALE_COLS

MODEL_DIR = "models"

DEFAULT_THRESHOLDS = {
    "auto_block": 0.85,  # High confidence fraud -> block ngay
    "review": 0.35,       # Uncertain -> manual review; < review -> approve
}


def make_decision(fraud_score: float, thresholds: dict = None) -> dict:
    thresholds = thresholds or DEFAULT_THRESHOLDS
    if fraud_score >= thresholds["auto_block"]:
        return {"action": "BLOCK", "reason": "High fraud probability", "score": fraud_score, "confidence": "HIGH"}
    elif fraud_score >= thresholds["review"]:
        return {"action": "REVIEW", "reason": "Moderate fraud probability — requires manual check", "score": fraud_score, "confidence": "MEDIUM"}
    else:
        return {"action": "APPROVE", "reason": "Low fraud probability", "score": fraud_score, "confidence": "HIGH"}


def load_model_artifacts():
    model = joblib.load(f"{MODEL_DIR}/xgb_model.joblib")
    scaler = joblib.load(f"{MODEL_DIR}/scaler.joblib")
    feature_cols = joblib.load(f"{MODEL_DIR}/feature_cols.joblib")
    return model, scaler, feature_cols


def predict_transaction(transaction_dict: dict, model, scaler, feature_cols, thresholds=None) -> dict:
    """End-to-end prediction cho 1 giao dịch mới (dict với Time, Amount, V1..V28)."""
    df_input = pd.DataFrame([transaction_dict])
    df_input = build_features(df_input)
    df_input[SCALE_COLS] = scaler.transform(df_input[SCALE_COLS])

    fraud_score = model.predict_proba(df_input[feature_cols])[:, 1][0]
    result = make_decision(fraud_score, thresholds)
    result["transaction"] = transaction_dict
    return result


if __name__ == "__main__":
    model, scaler, feature_cols = load_model_artifacts()
    sample_transaction = {
        "Time": 50000, "Amount": 150.0,
        **{f"V{i}": 0.0 for i in range(1, 29)},  # thay bằng giá trị thật khi test
    }
    print(predict_transaction(sample_transaction, model, scaler, feature_cols))
