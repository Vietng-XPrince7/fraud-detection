# Fraud Detection & Graph-Based AML System

Repository được tổ chức theo hai giai đoạn phát triển rõ ràng:

1. **V1 — ULB Credit Card Fraud Baseline (`baselines/ulb_v1/`)** *(Đã hoàn thiện & đóng băng)*:
   - Pipeline phát hiện gian lận thẻ tín dụng trên dữ liệu ULB (`284,807` giao dịch) với chronological split, `FraudFeatureBuilder` chống data leakage, cost-sensitive threshold tuning và decision system.
   - Xem chi tiết kiến trúc, kết quả (`XGBoost PR-AUC = 0.7757`, giảm `74.9%` chi phí trên test) và hướng dẫn chạy tại [baselines/ulb_v1/README.md](baselines/ulb_v1/README.md).

2. **V2 — Graph-Based AML + Subgraph Explainability + Grounded SAR Copilot** *(Đang triển khai theo từng mốc)*:
   - Phát hiện rửa tiền trên đồ thị đa cạnh có hướng (`IBM AML HI-Small`) với khóa nhân quả thời gian `t < t*`, GNNExplainer + kiểm chứng Fidelity, Deterministic Pattern Detector, Priority Triage Engine và Grounded SAR Copilot kèm Exact Tuple-Match Validator.

## Quick Verification (V1 Baseline)
```bash
pytest baselines/ulb_v1/tests/ -v
python baselines/ulb_v1/src/predict.py
```
