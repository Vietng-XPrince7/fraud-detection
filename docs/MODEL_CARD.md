# Model Card — Graph-Based AML & Financial Crime Triage

## Mục tiêu và phạm vi

Hệ thống V2 xếp hạng giao dịch để điều tra viên rà soát trong ngân sách `daily_k` theo ngày UTC. Điểm ưu tiên `p_cal × log1p(amount_usd)` cân bằng điểm rủi ro đã hiệu chỉnh và quy mô giao dịch. `amount_usd` biểu thị giá trị luân chuyển. Trên 300 lượt rà soát ở `daily_k=100`, XGBoost tìm được 169 ca dương với công thức này, 160 ca khi xếp theo xác suất và 18 ca khi nhân tuyến tính với số tiền. V1 ULB giải bài toán gian lận thẻ với ngưỡng quyết định và chi phí FN/FP giả định riêng. V2 là demo hỗ trợ điều tra trên dữ liệu mô phỏng và xuất bản nháp SAR để con người xem xét. [M2 Test report](../reports/v2/m2_xgb_real/summary.json) · [ULB V1 baseline](../baselines/ulb_v1/README.md)

## Dữ liệu và bất biến thời gian

- **Cửa sổ.** IBM AML HI-Small giữ đúng 01–10/09/2022 UTC với **5.077.237 giao dịch** và **4.522 ca dương (0,0891%)**. Đuôi sau ngày 10 có 655 ca dương trong 1.108 dòng (**59,12%**). Train/Val/Test 60/20/20 được chốt ở ranh giới phút. Test có 1.015.418 giao dịch và 1.143 ca dương. [EDA](../reports/v2/eda_ibm_aml.json) · [So sánh M3.5](../reports/v2/m3_gnn_real/comparison_report.json)
- **Định danh và số tiền.** Chuẩn hóa zero-padding của Bank ID trước khi nối dữ liệu, giữ account dưới dạng chuỗi và giữ `float64` cho số tiền và quy đổi USD. EDA ghi nhận 417 giao dịch dương có thay đổi ở trường số tiền trả khi downcast sang `float32`. Tỷ giá, từ điển danh mục và Bank ID embedding được khớp trên Train. [EDA](../reports/v2/eda_ibm_aml.json) · [Tỷ giá Train](../reports/v2/m2_xgb_real/fx_rates_train.json)
- **Đồ thị.** Cả thời điểm và thứ tự giao dịch lịch sử phải nhỏ hơn target (`ts_epoch < target.ts_epoch` và `tx_seq < target.tx_seq`). Message passing bỏ 590.819 self-loop trong cửa sổ, giữ các giao dịch này làm target và gắn chung `orig_tx_id` cho hai hướng MP. Fanout `[15, 10]` kiểm soát super-hub ở 2 hop. Trong 30 mục EDA đã lấy mẫu, 2-hop không giới hạn fanout có thể đạt 277.376 cạnh sau khi bỏ self-loop. [EDA](../reports/v2/eda_ibm_aml.json) · [GNN M3.5](../reports/v2/m3_gnn_real/gnn_report.json) · [Cấu hình V2](../configs/v2_aml.yaml)

## Chất lượng dự báo trên cùng tập Test

| Mô hình | PR-AUC | ROC-AUC | PR-AUC ACH | PR-AUC non-ACH | Precision@100/ngày | Chi phí rà soát/TP* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost, Isotonic | 0,2307 | 0,9790 | 0,2626 | 0,005644 | 56,33% | $44,38 |
| Directed GNN, Platt | 0,0202 | 0,8910 | 0,0366 | 0,000451 | 4,67% | $535,71 |
| Fusion, fit trên Val | 0,2322 | 0,9780 | 0,2641 | 0,004891 | 55,33% | $45,18 |

\* Giả định $25 mỗi lượt rà soát, cùng ngân sách 300 lượt trên ba ngày Test. Fusion cho trọng số logit GNN **−0,0551**. XGBoost phát hiện 169/300 ca dương trong hàng đợi, Fusion 166/300 và GNN 14/300. Khoảng cách trên non-ACH là giới hạn quan trọng của cả ba mô hình. [So sánh M3.5](../reports/v2/m3_gnn_real/comparison_report.json) · [Trọng số Fusion](../reports/v2/m3_gnn_real/gnn_report.json)

**Calibration.** Trên Test M2, Platt giữ PR-AUC XGBoost ở **0,2533** với Brier **0,000996**. Isotonic có Brier **0,000962** và PR-AUC **0,2307** do các nhóm đồng điểm trong thứ hạng. Bảng 1-1 dùng artifact Isotonic của M3.5. Với GNN trên Val, Platt giảm Brier từ **0,529265** xuống **0,001052** và giữ PR-AUC **0,024938**. Kết quả Copilot dùng `p_cal` và hạng của GNN M3.5 để nhất quán với các giải thích M4. [Calibration M2](../reports/v2/m2_xgb_real/summary.json) · [Calibration M3.5](../reports/v2/m3_gnn_real/gnn_report.json)

## Explainability và giới hạn

M4 đánh giá 139 giao dịch duy nhất, gồm top 100 theo `priority_score` và mẫu bổ sung theo 8 typology. Trên top 100, xóa 20 giao dịch được Explainer xếp cao nhất cho Fidelity+ **10,844 điểm %** ở ACH, xóa ngẫu nhiên cho **5,546 điểm %**. Ở non-ACH, hai mức lần lượt là **0,694** và **0,041 điểm %**. Xóa toàn bộ lịch sử làm điểm giảm **24,29 điểm % ACH** và **27,51 điểm % non-ACH** trong khi giữ thuộc tính target và ngân hàng. Sigmoid gần 1 có thể nén khác biệt logit, vì vậy báo cáo lưu cả hai thang đo. [Fidelity M4](../reports/v2/m4_explainability/summary.json)

Structural Agreement là **6/40 (15%)**, hoặc **6/35 (17,1%)** trên typology có quy tắc. Typology trong `Patterns.txt` có thể cần các bước xảy ra sau target. Cửa sổ strictly-past, fanout 2-hop và top-20 còn có thể cắt mất cạnh cần thiết để khép motif. Đây là mức khớp trên một mẫu nhỏ có nhãn. [Structural Agreement M4](../reports/v2/m4_explainability/summary.json)

## Kiểm soát GenAI và quyền quyết định

EvidencePack nối giao dịch Test với lịch sử strictly-past và danh sách witness. Guard kiểm tra toàn bộ Markdown theo cấu trúc cho phép và đối chiếu citation, hướng luồng, số tiền USD (tối đa 1 cent sai số hiển thị), UTC timestamp, phương thức và motif theo từng `tx_id`. Khi nhà cung cấp trả lỗi hoặc draft vi phạm, pipeline ghi mã lỗi, sinh lại bằng Jinja/Python template và kiểm định lần nữa trước khi xuất. [Báo cáo M5](../reports/v2/m5_copilot/summary.json)

Jinja và mock `offline_grounded` mỗi chế độ đạt **24/24** bản nháp qua guard ngay lần đầu, với **12 ACH và 12 non-ACH**. Guard phát hiện **96/96** bản nháp bị sửa có chủ đích và xác minh **96/96** bản fallback. Kết quả giới hạn ở các ca thử và định dạng cho phép. Nhà cung cấp API bên ngoài chưa được benchmark. Bản nháp dùng trong luồng rà soát, còn nhận định và quyết định xử lý thuộc về điều tra viên. [Stress test M5](../reports/v2/m5_copilot/summary.json) · [Bản nháp mẫu](../reports/v2/m5_copilot/sample_sars/tx_4745570.md)
