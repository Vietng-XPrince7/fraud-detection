# Fraud Detection System

## Problem
Credit card fraud costs financial institutions billions annually. Project này xây một
fraud detection system cân bằng giữa fraud recall và false positive rate bằng
cost-sensitive threshold tuning.

## Dataset
- **Source:** Kaggle — Credit Card Fraud Detection (`mlg-ulb/creditcardfraud`)
- **Size:** 284,807 transactions
- **Fraud rate:** ~0.17% (severe class imbalance)
- **Note:** V1–V28 là PCA features (tên gốc đã bị ẩn vì NDA)
- **Time:** số giây kể từ giao dịch đầu tiên trong ~2 ngày, KHÔNG phải giờ trong ngày thật

## Approach
EDA → Feature Engineering (fit chỉ trên train) → Modeling → Threshold Tuning (trên validation)
→ Business Impact (trên test) → Decision System

## Evaluation protocol
- **Split theo thời gian:** train 60% (cũ nhất) | validation 20% | test 20% (mới nhất).
- **Validation:** early stopping của XGBoost + chọn threshold (`review`, `auto_block`).
- **Test:** chỉ dùng trong `evaluate.py`, threshold đã cố định từ validation.
  Cột "oracle" trong output chỉ để thấy mức lạc quan nếu chọn threshold trên chính test.
- **CV:** `TimeSeriesSplit` trên train; mỗi fold fit lại feature builder.
- Test chỉ có vài chục–vài trăm fraud nên PR-AUC rất nhiễu: `evaluate.py` in kèm khoảng tin cậy 95% (bootstrap).

## Results
_(lấy từ `baselines/ulb_v1/reports/results.json` trên tập test 56,745 giao dịch)_

| Model | PR-AUC (test, 95% CI) | Recall @ val-optimal | Precision @ val-optimal |
|-------|-----------------------|----------------------|-------------------------|
| Logistic Regression | 0.7137 (0.593–0.821) | 0.7703 | 0.3851 |
| XGBoost | 0.7757 (0.677–0.870) | 0.7568 | 0.8615 |

## Business Impact
_(chi phí trên test set với `COST_FN = 120`, `COST_FP = 8` trong `baselines/ulb_v1/src/evaluate.py`)_

| Scenario | Cost on test set (XGBoost) |
|----------|----------------------------|
| No model | $8,880 |
| Default threshold (0.5) | $2,280 |
| Val-optimal threshold (0.80) | $2,232 (-74.9% vs No model) |

## Decision System
| Score | Action |
|-------|--------|
| ≥ auto_block | Auto Block |
| review ≤ score < auto_block | Manual Review |
| < review | Approve |

`review` và `auto_block` được `evaluate.py` ghi vào `models/thresholds.json`, `predict.py` tự đọc.
`auto_block = null` nghĩa là không có threshold nào đạt precision mục tiêu với đủ mẫu → không tự động chặn.

## Limitations
- V1–V28 là PCA features: model không interpretable ở mức feature gốc
- Không có card/user ID: không làm được behavioral features theo chuỗi giao dịch của từng thẻ
- Feature từ `Time` (hour, is_night, ...) chỉ là proxy; chạy `--no-time-features` để ablation
- Threshold tĩnh: hệ thống production nên dùng adaptive threshold
- Dataset từ 2013: fraud pattern có thể đã thay đổi

## How to Run
```bash
pip install -r requirements.txt
pytest baselines/ulb_v1/tests/ -q     # kiểm tra no-leakage + train/serve consistency

# Cách 1 — test nhanh pipeline (dùng sample có sẵn trong repo)
python baselines/ulb_v1/src/train.py --sample
python baselines/ulb_v1/src/evaluate.py

# Cách 2 — train thật:
# 1. Tải creditcard.csv từ https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# 2. Đặt vào data/raw/creditcard.csv (hoặc baselines/ulb_v1/data/raw/creditcard.csv)
python baselines/ulb_v1/src/train.py
python baselines/ulb_v1/src/evaluate.py
python baselines/ulb_v1/src/predict.py

# (tuỳ chọn) tạo lại sample từ data thật
python baselines/ulb_v1/scripts/make_sample.py
```
Có thể chạy tất cả lệnh từ thư mục gốc repo hoặc từ `baselines/ulb_v1/`.

## Key Files
- `baselines/ulb_v1/src/data.py` — load data (1 nguồn duy nhất) + split theo thời gian
- `baselines/ulb_v1/src/features.py` — `FraudFeatureBuilder`: mọi thống kê học từ train, lưu trong 1 object
- `baselines/ulb_v1/src/train.py` — LR baseline + XGBoost + TimeSeriesSplit CV; lưu `builder/xgb/lr/meta`
- `baselines/ulb_v1/src/evaluate.py` — PR-AUC, threshold sweep trên validation, business cost trên test
- `baselines/ulb_v1/src/predict.py` — decision system + inference (đọc `thresholds.json`)
- `baselines/ulb_v1/tests/test_pipeline.py` — test leakage / train-serve consistency / split
