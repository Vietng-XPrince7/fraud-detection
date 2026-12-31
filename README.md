# Graph-Based AML & Financial Crime Triage

Pipeline AML xếp hạng giao dịch trong ngân sách rà soát hằng ngày, truy xuất bằng chứng trên đồ thị strictly-past và xuất bản nháp SAR có trích dẫn từng giao dịch. Demo dùng dữ liệu mô phỏng IBM AML HI-Small. Điều tra viên xem hàng đợi, luồng tiền liên quan và bản nháp SAR đã qua kiểm định.

## Kết quả trên HI-Small

| Hạng mục | Kết quả |
| --- | --- |
| Quy mô và Test | 5.077.237 giao dịch trong cửa sổ 10 ngày. Test 1.015.418 giao dịch, 1.143 ca dương. |
| Xếp hạng AML | XGBoost Isotonic đạt PR-AUC **0,2307** và **169/300** cảnh báo đúng ở `daily_k=100`. GNN Platt đạt **0,0202**, Fusion đạt **0,2322**. |
| Giải thích GNN | Trên top 100, xóa lịch sử làm điểm giảm trung bình **24,29 điểm %** ở ACH và **27,51 điểm %** ở non-ACH. |
| SAR Copilot | Jinja và grounded mock cùng qua kiểm định **24/24**. Guard phát hiện **96/96** bản nháp bị sửa và xác minh đủ **96/96** fallback. |

[Model Card](docs/MODEL_CARD.md) · [So sánh mô hình](reports/v2/m3_gnn_real/comparison_report.json) · [Fidelity](reports/v2/m4_explainability/summary.json) · [Benchmark SAR](reports/v2/m5_copilot/summary.json) · [Bản nháp SAR mẫu](reports/v2/m5_copilot/sample_sars/tx_4745570.md)

## Luồng xử lý

1. Chuẩn hóa giao dịch và nhãn typology, lọc cửa sổ 10 ngày, chia Train/Val/Test theo thời gian.
2. Chấm điểm bằng XGBoost hoặc Directed Multigraph GNN, hiệu chỉnh xác suất và xếp hạng trong ngày theo `p_cal × log1p(amount_usd)`.
3. Giải thích GNN trên causal 2-hop, gộp hai hướng message passing theo `orig_tx_id` và kiểm tra Fidelity so với xóa ngẫu nhiên.
4. Ghép bằng chứng với hàng đợi Test. Guard đối chiếu từng tuple được trích dẫn và dùng lại template đã kiểm định khi bản nháp từ nhà cung cấp bị từ chối.

## Chạy demo và kiểm thử

Dashboard Streamlit đọc báo cáo JSON đã có trong repo. Dùng ngày `2022-09-09`, ngân sách top 100 và chọn giao dịch `4745570` để xem một ca `GATHER-SCATTER`.

```powershell
.\env\Scripts\python.exe -m streamlit run app/triage_dashboard.py
.\env\Scripts\python.exe -m scripts.run_m4_explain --smoke-test
.\env\Scripts\pytest.exe -v
```

Môi trường kiểm chứng dùng Python 3.11, `requirements.txt`, `torch==2.6.0+cpu` và `torch-geometric==2.8.1`. Streamlit chỉ dùng cho dashboard. Jinja2 dùng khi có sẵn, với Python template làm phương án dự phòng.

### Chạy lại M4 và M5 trên Test

Đặt `gnn_preds_test.parquet` của Mốc 3.5 tại `reports/v2/m3_gnn_real/` để chạy lại benchmark M5 offline từ `sample_explanations.json`. Để chạy lại cả M4 cần thêm `gnn_model.pt` và bộ giao dịch đã chuẩn hóa tại `data/processed/hi_small_check/`. Các artifact nặng được lưu ngoài Git. Nếu có quyền vào Modal Volume của dự án, có thể tải checkpoint và dự đoán đã lưu bằng `modal volume get aml-v2-vol artifacts/gnn/gnn_model.pt` và `modal volume get aml-v2-vol artifacts/gnn/gnn_preds_test.parquet`, truyền thêm đường dẫn đích dưới `reports/v2/m3_gnn_real/`. Chế độ M4 và M5 dưới đây chạy trên máy cục bộ.

```powershell
.\env\Scripts\python.exe -m scripts.run_m4_explain
.\env\Scripts\python.exe -m scripts.run_m5_copilot
```

`offline_grounded` là chế độ mặc định của M5. Để dùng endpoint tương thích Chat Completions, đặt `SAR_API_URL` là URL hoàn chỉnh, `SAR_MODEL` và `SAR_API_KEY`, rồi truyền `--provider api`. Chế độ này gửi EvidencePack tới endpoint đã cấu hình. Guard và đường fallback vẫn áp dụng trước khi xuất báo cáo.

## Baseline V1

Pipeline ULB Credit Card Fraud lưu riêng trong [`baselines/ulb_v1/`](baselines/ulb_v1/README.md), đạt PR-AUC **0,7757** trên Test và giảm **74,9%** chi phí mô phỏng theo giả định FN/FP của V1. [Kết quả V1](baselines/ulb_v1/reports/results.json) · [Nhật ký kỹ thuật](docs/LEARNING_LOG.md)
