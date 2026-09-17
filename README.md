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

## Approach
EDA → Feature Engineering → Modeling → Threshold Tuning → Business Impact → Decision System

## Results
_(điền sau khi chạy train.py + evaluate.py)_

| Model | PR-AUC | Recall @ optimal | Precision @ optimal |
|-------|--------|-------------------|-----------------------|
| Logistic Regression | | | |
| XGBoost | | | |

## Business Impact
_(điền số liệu thực tế từ reports/results.json)_

| Scenario | Monthly Cost |
|----------|-------------|
| No model | |
| Default threshold (0.5) | |
| Optimal threshold | |

## Decision System
| Score | Action |
|-------|--------|
| ≥ auto_block | Auto Block |
| review ≤ score < auto_block | Manual Review |
| < review | Approve |

## Limitations
- V1–V28 là PCA features: model không interpretable ở mức feature gốc
- Không có user history thật: behavioral features chỉ là approximation
- Threshold tĩnh: hệ thống production nên dùng adaptive threshold
- Dataset từ 2013: fraud pattern có thể đã thay đổi

## How to Run
```bash
pip install -r requirements.txt

# Cách 1 — test nhanh pipeline (không cần tải dataset, dùng sample có sẵn trong repo)
python src/train.py --sample

# Cách 2 — train thật:
# 1. Tải creditcard.csv từ https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# 2. Đặt vào data/raw/creditcard.csv
python src/train.py
python src/evaluate.py
```

## Key Files
- `src/features.py` — feature engineering pipeline
- `src/train.py` — training (LR baseline + XGBoost + CV)
- `src/evaluate.py` — PR-AUC, threshold sweep, business cost
- `src/predict.py` — decision system + production inference
