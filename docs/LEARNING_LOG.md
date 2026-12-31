# Engineering & Data Science Learning Log (V1 ULB → V2 Graph-Based AML)

> **Quy tắc duy trì (bắt buộc):**
> Sau khi hoàn tất mỗi mốc tiếp theo (**M3, M3.5, M4, M5**), bắt buộc cập nhật thêm lỗi mới gặp, quyết định kỹ thuật, trade-off và số liệu đối chứng thực tế vào file này trước khi báo cáo hoàn thành mốc.
>
> **Cấu trúc chuẩn mỗi mục:** **Hiện tượng → Nguyên nhân gốc → Cách xử lý → Bài học DS / Góc nhìn phỏng vấn.**

---

## Mốc 0 — Định vị Nghiệp vụ & Bảo toàn Baseline V1

### 0.1. Phân biệt Fraud vs AML & mục tiêu bài toán
- **Hiện tượng:** Dễ có xu hướng bê nguyên pipeline phát hiện gian lận thẻ (V1 ULB Credit Card) và thước đo `Cost = FN × COST_FN + FP × COST_FP` sang bài toán AML (V2 IBM AML).
- **Nguyên nhân gốc:** Hai nghiệp vụ có bản chất hoàn toàn khác nhau:
  - **Fraud (ULB V1):** Kẻ gian chiếm đoạt trực tiếp tiền từ thẻ/tài khoản → ngân hàng chịu **chargeback** ngay, quyết định real-time (`APPROVE / REVIEW / BLOCK`) với một ngưỡng tĩnh.
  - **AML (IBM AML V2):** Tiền bất hợp pháp được **che giấu nguồn gốc qua mạng lưới nhiều bước** (fan-out, cycle, scatter-gather...), mục tiêu không phải "auto-block" mà là **triage xếp hạng cảnh báo** trong ngân sách điều tra viên cố định (`top-k`/ngày) để lập hồ sơ **SAR** gửi cơ quan quản lý.
- **Cách xử lý:** Đóng băng V1 thành baseline lịch sử độc lập tại `baselines/ulb_v1/` (bảo toàn 6/6 unit test, `XGBoost PR-AUC = 0.7757`, giảm `74.9%` chi phí từ `$8,880` xuống `$2,232`), và xây V2 hoàn toàn xoay quanh **Graph + Triage + Explainability + Grounded SAR**.
- **Bài học DS / Góc nhìn phỏng vấn:** Hiểu đúng mục tiêu kinh doanh quyết định cách chọn kiến trúc, metric và giao diện sản phẩm. Áp sai bài toán sẽ dẫn đến tối ưu sai metric.

### 0.2. Không gọi `p × Amount` là `Expected Loss` trong AML
- **Hiện tượng:** Thói quen đặt tên biến `expected_loss = p_cal * amount_usd` khi ưu tiên cảnh báo.
- **Nguyên nhân gốc:** Trong AML, giá trị giao dịch chạy qua tài khoản **không phải khoản lỗ kế toán trực tiếp** của ngân hàng (tiền có thể chỉ đi ngang qua nhiều lớp trung gian). Gọi là `Expected Loss` là sai bản chất tài chính/tuân thủ.
- **Cách xử lý:** Đổi toàn bộ thuật ngữ trong code, report JSON và UI sang **`priority_score`** (hoặc `risk_weighted_volume`), gắn với ngân sách điều tra viên (`top-k`/ngày) và đo `Review Cost per True Alert`.
- **Bài học DS / Góc nhìn phỏng vấn:** Reviewer kỹ thuật/Domain Expert (Ngân hàng, Fintech) rất nhạy với thuật ngữ nghiệp vụ. Dùng đúng ngôn ngữ domain chứng minh hiểu bản chất sản phẩm chứ không chỉ chạy mô hình.

---

## Mốc 1 & 1.5 — Kỷ luật Dữ liệu thật vs Synthetic (`IBM AML HI-Small`)

### 1.1. Smoke-test pass 100% trên `synthetic_mini` vẫn chưa đủ
- **Hiện tượng:** Mốc 1 pass `14/14` unit tests trên dữ liệu giả lập, nhưng khi kiểm toán trên 3 file thật (`HI-Small_Trans.csv` `5,078,345` dòng, `HI-Small_accounts.csv` `518,581` dòng, `HI-Small_Patterns.txt` `3,209` dòng) vẫn phát hiện nhiều bẫy dữ liệu và nút thắt bộ nhớ.
- **Nguyên nhân gốc:** Dữ liệu giả lập sạch hơn dữ liệu thật ở độ lớn, phân phối đuôi nặng (`max = 1.046T`), số chữ số có nghĩa, zero-padding và cấu trúc super-hub.
- **Cách xử lý:** Bổ sung **Mốc 1.5** (`scripts/eda_ibm_aml.py` → `reports/v2/eda_ibm_aml.json` + chạy thử ETL thật trước khi sang Mốc 2).
- **Bài học DS / Góc nhìn phỏng vấn:** Synthetic data dùng để test logic/causality (CI nhanh); **bắt buộc có bước data audit trên dữ liệu thật** trước khi khóa ETL và thiết kế model.

### 1.2. Bẫy Excel phá hỏng mã hex trông giống Scientific Notation
- **Hiện tượng:** Regex `^[0-9.]+[eE][+-]?[0-9]+$` khớp **`19,996` `Account Number`** (VD: `808939E80`, `80E535540`) và **`20,051` `Entity ID`** (VD: `80062E240`, `8000E7320`) trong `HI-Small_accounts.csv`.
- **Nguyên nhân gốc:** Đây là **mã hex 9 ký tự hợp lệ** tình cờ chứa chữ `E` giữa các chữ số — file CSV gốc không bị hỏng, nhưng nếu mở/lưu bằng Excel (hoặc pandas ép kiểu số), chúng sẽ bị biến dạng thành float kiểu `8.09E+85`.
- **Cách xử lý:** Luôn đọc mọi cột ID bằng `dtype=str, keep_default_na=False` trong cả `eda_ibm_aml.py` và `ibm_aml_loader.py` (tránh luôn việc chuỗi `"NA"`/`"NULL"` thành `NaN`).
- **Bài học DS / Góc nhìn phỏng vấn:** Không bao giờ dùng Excel để xử lý/lưu CSV chứa ID định danh. Luôn chỉ định tường minh `dtype=str` cho khóa chính/khóa ngoại.

### 1.3. Bẫy zero-padding Bank ID khi join giữa 3 file
- **Hiện tượng:** Join khóa thô `(Bank ID, Account Number)` giữa `HI-Small_Trans.csv` và `HI-Small_accounts.csv` khớp đúng **`0.0%`**.
- **Nguyên nhân gốc:** **`100%`** dòng trong `Trans.csv` (`5,078,345/5,078,345`) có số `0` đứng đầu ở cả `From Bank` và `To Bank`, trong khi `accounts.csv` có **`0%`** số `0` đầu; `Patterns.txt` cũng có `100%` dòng mang số `0` đầu (`021174`, `00220`).
- **Cách xử lý:** Tách helper dùng chung `normalize_bank_id()` (`s.lstrip("0") or "0"` cho chuỗi số) và `normalize_account_id()` (`strip().upper()`) trong `ibm_aml_loader.py`, import trực tiếp sang `patterns_parser.py` → tỷ lệ khớp vọt từ `0.0%` lên **`100.0%`** (`515,088` node trong Trans gốc).
- **Bài học DS / Góc nhìn phỏng vấn:** Chuẩn hóa khóa (canonical key normalization) phải là **single source of truth** dùng chung giữa loader, matcher và graph builder.

### 1.4. Bẫy `float32` precision drift trên số tiền 9–12 chữ số
- **Hiện tượng:** `417 / 5,177` giao dịch laundering thật bị lệch số tiền (cả `Amount Paid` và `Amount Received`) nếu downcast sang `float32` trước khi match `Patterns.txt` (VD: `5738987.96` → `5738988.0`). Ngoài ra có `2` trường số tiền >2 chữ số thập phân (crypto) và `max_amount_significant_digits = 12`.
- **Nguyên nhân gốc:** `float32` chỉ giữ được ~7 chữ số thập phân có nghĩa, không đủ cho giao dịch hàng triệu–nghìn tỷ.
- **Cách xử lý:** Giữ nguyên **`float64`** trong `load_ibm_aml()` và dùng `round(float(val), 6)` khi tạo chữ ký match trong `patterns_parser.py` → thêm test hồi quy (`5738987.96`, `0.004215`), kết quả ETL thật khớp **`2,554 / 2,554` (`100.00%`)** dòng pattern trong cửa sổ `01–10/09`, `reconciliation_exact = True`.
- **Bài học DS / Góc nhìn phỏng vấn:** Chỉ downcast sang `float32` ở tầng tensor cuối cùng (đã `log1p`/scale), **không bao giờ** downcast raw amounts dùng làm khóa join hoặc đối soát SAR.

### 1.5. Bẫy Simulator Tail Artifact ở ngày 11–18/09
- **Hiện tượng:** Cửa sổ chính `2022-09-01 .. 2022-09-10` có `5,077,237` dòng với tỷ lệ laundering **`0.0891%`** (`4,522` ca). Nhưng từ ngày `11–18/09` chỉ còn `1,108` dòng mà có tới **`655` ca laundering (`59.12%`!)** — riêng ngày 18 là `72.73%`.
- **Nguyên nhân gốc:** Trong `Patterns.txt`, có **`102` block** bắt đầu trong `01–10/09` bị tràn **`645` dòng** sang sau ngày `10/09`, trong khi giao dịch nền (normal) đã dừng sinh ở cuối ngày 10.
- **Cách xử lý:** **Lọc cứng `2022-09-01 .. 2022-09-10`**. Nếu giữ đuôi 11–18, Test sẽ bị phồng giả tạo từ `1,143` (`0.1126%`, sát Val `0.1066%`) lên `1,797` (`0.1770%`), làm điểm PR-AUC / Recall đẹp ảo. Giữ `window_filter_stats.json` để minh bạch trong Model Card.
- **Bài học DS / Góc nhìn phỏng vấn:** Luôn vẽ bảng phân bố nhãn **theo từng ngày** trước khi chia tập theo thời gian — dữ liệu giả lập (và cả log sản xuất thực) thường có artifact ở đầu/cuối cửa sổ thu thập.

### 1.6. Tối ưu RAM cho FIFO Pattern Matching trên `5.08M` dòng
- **Hiện tượng:** Bản M1 đầu tiên duyệt `itertuples()` qua toàn bộ `5M` dòng để tạo dict/deque FIFO, gây tốn hàng GB RAM và chậm.
- **Nguyên nhân gốc:** `HI-Small_Patterns.txt` chỉ chứa `3,209` dòng (100% có `label = 1`), không cần lập chỉ mục cho `5M` dòng nền.
- **Cách xử lý:** **Two-tier indexing** trong `patterns_parser.py` — Tier 1 chỉ index `is_laundering == 1` (`4,522` dòng); Tier 2 fallback quét đúng các dòng trùng `(ts_epoch, from_node)` cho chữ ký nào còn thiếu (thực tế `tier2 = 0`). Kết hợp FIFO consumption và bảng cầu multi-label `(tx_id, pattern_id, typology)` + nhóm `UNPATTERNED` (`1,968` ca). Toàn bộ ETL `5.08M` dòng chạy xong trong **`29.45s`**, RSS chỉ **`828.7 MB`**.
- **Bài học DS / Góc nhìn phỏng vấn:** Lọc không gian tìm kiếm trước khi xây cấu trúc dữ liệu Python thường đem lại mức tăng tốc 100×–1000× và tiết kiệm hàng GB RAM.

### 1.7. Self-loop (`Reinvestment`) & Bùng nổ Super-hub (`2-hop`)
- **Hiện tượng:** Toàn tập có `591,212` self-loops (`11.64%`), trong đó **`Reinvestment` chiếm `481,056` dòng (100% self-loop, `0%` laundering)**; `ACH` có `11` laundering self-loops. Ngoài ra, kích thước subgraph nhân quả 2-hop (30 mẫu laundering ở 20% cuối) cực kỳ lệch:
  - Có self-loop: `median = 360`, `p95 = 136,206`, **`max = 296,897`**.
  - Bỏ self-loop: `median = 554`, `p95 = 170,540`, **`max = 277,376`**.
- **Nguyên nhân gốc:** Đồ thị tài chính có cấu trúc scale-free (vài tài khoản/trung tâm thanh toán đóng vai trò super-hub).
- **Cách xử lý:** Giữ nguyên mọi dòng trong `transactions.parquet`, thêm feature `is_self_loop` cho XGBoost (M2); sang GNN (M3) **loại cạnh self-loop khỏi message passing** nhưng vẫn chấm điểm đủ target edges; bắt buộc dùng neighbor sampling (`num_neighbors`) và cap cạnh mỗi node ở Explainer (M4).
- **Bài học DS / Góc nhìn phỏng vấn:** Hiểu độ phân bố bậc/subgraph trước khi thiết kế GNN giúp tránh OOM trên GPU và ngăn super-hub làm "nhiễu loãng" embedding của lân cận.

### 1.8. Nhân quả thời gian nghiêm ngặt (`Strict Temporal Causality`)
- **Hiện tượng:** `HI-Small_Trans.csv` chỉ có độ phân giải timestamp theo **phút** (`YYYY/MM/DD HH:MM`), nên nhiều giao dịch có cùng `ts_epoch`.
- **Nguyên nhân gốc:** Nếu chỉ lọc `edge.tx_seq < target.tx_seq` hoặc dùng random split / `LinkNeighborLoader` mặc định (`<=`), model vẫn nhìn thấy giao dịch cùng phút hoặc tương lai.
- **Cách xử lý:** Split 60/20/20 snap vào đúng **ranh giới đổi timestamp** (`max(train.ts) < min(val.ts) < ...`), và áp khóa kép **`edge.ts_epoch < target.ts_epoch AND edge.tx_seq < target.tx_seq`** đồng bộ ở Feature, GNN, Explainer và EvidencePack.
- **Bài học DS / Góc nhìn phỏng vấn:** Trong dữ liệu sự kiện thực tế, luôn có hiện tượng đồng timestamp (tie). Chính sách nhân quả nghiêm ngặt phải xử lý rõ cả **cùng timestamp** lẫn ranh giới split.

---

## Mốc 2 & 2.5 — Feature Engineering, Calibration, Shortcut Learning & Triage

### 2.1. Tối ưu độ phức tạp rolling window trên Super-hub (`O(N · D_hub) → O(N)`)
- **Hiện tượng:** Lần chạy thật đầu tiên của `past_entity_features.py` trên `5.08M` dòng bị treo >3 phút ngay trong bước trích đặc trưng.
- **Nguyên nhân gốc:** Với mỗi giao dịch mới, code duyệt lại toàn bộ phần tử trong `deque` (`for ts_prev, amt_prev in uh:`) — trên super-hub có bậc `D_hub` lớn, chi phí phình lên `O(N · D_hub)`.
- **Cách xử lý:** Dùng **deque + mảng running sum riêng cho từng cửa sổ (`1h / 6h / 24h`)**: mỗi giao dịch được push vào đúng 1 lần và pop ra tối đa 1 lần → **O(1) amortized per tx (`O(N)` tổng thể)**. Giữ nguyên kiến trúc 2 pha (`READ-ONLY < t` rồi mới `COMMIT t`). Thời gian chạy `5,077,237 × 33` còn **`138.33s`**, RSS **`2,608.5 MB`**.
- **Bài học DS / Góc nhìn phỏng vấn:** Với pipeline thời gian thực / 5M dòng, thuật toán streaming `O(1)` amortized là kỹ năng bắt buộc — khác biệt giữa "chạy xong trong 2 phút" và "timeout".

### 2.2. FX Converter không leakage & lỗi đảo chiều cạnh BFS
- **Hiện tượng:** Unit test `test_fx_converter_fits_only_on_train_and_handles_extremes` báo fail ngay khi mới viết: `Euro → USD` ra `0.9175` thay vì `1.09` (`1 / 1.09`).
- **Nguyên nhân gốc:** Khi dựng đồ thị quy đổi chéo tiền tệ bằng BFS từ `US Dollar`, cạnh `adj["US Dollar"]` vô tình lưu chiều `1 USD → X EUR` thay vì `1 EUR → X USD`.
- **Cách xử lý:** Đảo lại hướng lưu `adj[known_curr].append((other_curr, other_in_known))`, kiểm chứng tất cả phép nhân bằng `float64` trước `log1p(amount_usd)`. Kết quả trên Train thật: resolve sạch **`15/15` tiền tệ (`fallbacks = []`)**, tỷ giá hợp lý (`EUR=1.1718`, `GBP=1.2917`, `JPY=0.0095`, `BTC=11,875.0`).
- **Bài học DS / Góc nhìn phỏng vấn:** Một unit test đơn giản với con số tự tính tay (Euro = 1.09 USD) đã cứu toàn bộ pipeline khỏi sai số hệ thống trên 5M giao dịch trước khi chạy thật.

### 2.3. Trade-off Calibration: `Platt Scaling` vs `Isotonic Regression`
- **Hiện tượng:** Trên dữ liệu thật (`Test` base rate = `0.001126`), `raw XGBoost` có `mean(p) = 0.04547` (**phồng gấp 40× thực tế**, `Brier = 0.02325`). Sau khi calibrate trên Train temporal OOF (`2,538,485` dòng):
  - `Platt`: `Brier = 0.000996`, `Log-Loss = 0.00481`, `mean(p) = 0.00104`, **`PR-AUC = 0.253325`**.
  - `Isotonic`: `Brier = 0.000962`, `Log-Loss = 0.00472`, `mean(p) = 0.00113`, **`PR-AUC = 0.230704` (`-0.0226`!)**.
- **Nguyên nhân gốc:** `scale_pos_weight = 1,325.74` kéo lệch xác suất raw mạnh. `Isotonic Regression` là hàm bậc thang không giảm (non-decreasing) nên tạo **nhiều điểm đồng hạng (tie)** ở vùng top tail hiếm dương, phá vỡ thứ hạng xếp hạng cảnh báo và kéo tụt `PR-AUC`.
- **Cách xử lý:** Ghi nhận **`Platt Scaling`** (đơn điệu chặt, giữ nguyên 100% thứ hạng `PR-AUC`!) là lựa chọn ưu tiên cho Triage & Fusion ở Mốc 3 (không chỉ chọn máy móc theo `Brier Score`).
- **Bài học DS / Góc nhìn phỏng vấn:** Calibration dưới extreme imbalance luôn phải kiểm tra song song **độ chính xác xác suất (`Brier`, `Log-Loss`)** VÀ **khả năng bảo toàn thứ hạng (`PR-AUC`, `Precision@k`)**.

### 2.4. Bằng chứng định lượng Shortcut Learning (`Payment Format == ACH`)
- **Hiện tượng:** Dù overall Test `ROC-AUC = 0.9790` nhìn rất cao, `PR-AUC` thực tế ở mức khiêm tốn (`0.2533` với Platt / `0.2307` với Isotonic). Đặc biệt:
  - **`payment_format_id`** là feature #1 theo gain (`42,390`, **>2×** vị trí #2 `from_unique_out_partners_past` = `20,378`).
  - Lát cắt **`ACH`** (`138,205` dòng, `999` pos): `PR-AUC = 0.2626`.
  - Lát cắt **`non-ACH`** (`877,213` dòng, `144` pos): **`PR-AUC = 0.0056`** (`ROC-AUC = 0.9292`).
  - Lát cắt **`Wire`** (`36,285` dòng, `0` pos): `pred_pos@0.5 = 0`, `max_p_cal = 0.0015`.
- **Nguyên nhân gốc:** Trong `HI-Small`, `ACH` chiếm `86.6%` tổng laundering còn `Wire` = `0%`, khiến XGBoost (chỉ thấy đặc trưng bảng + 1-hop) bám mạnh vào shortcut `Payment Format` thay vì học cấu trúc chuỗi giao dịch nhiều bước. Điểm mù rõ rệt ở `daily_k = 100`: `RANDOM` (`15.6%`), `BIPARTITE` (`17.3%`), `FAN-OUT` (`17.6%`), `CYCLE` (`20.0%`), **`UNPATTERNED` (`1.53%`)**.
- **Cách xử lý:** Dùng đây làm **cơ sở định lượng chuẩn** để đối chứng xem **Directed Multigraph GNN (Mốc 3)** có cải thiện thực chất trên lát cắt `non-ACH` và các typology đa bước (`CYCLE`, `SCATTER-GATHER`, `BIPARTITE`, `RANDOM`) hay không.
- **Bài học DS / Góc nhìn phỏng vấn:** `ROC-AUC = 0.98` trên dữ liệu mất cân bằng `0.1%` **gây ảo giác cực mạnh**. Slice evaluation (`ACH` vs `non-ACH`) + **typology breakdown** mới lột trần được shortcut của mô hình.

### 2.5. Bẫy Triage `prob_x_amount` trên dữ liệu đuôi nặng
- **Hiện tượng:** Dưới ngân sách `daily_k = 100` (Test 3 ngày UTC, `300` cảnh báo, `1,143` pos):
  - `prob_x_amount`: `TP = 18/300` (`Precision = 6.0%`, **`$416.67 / TP`**), **toàn bộ 10/10 cảnh báo cao nhất đều là FP** (`$65M – $1.34B` hợp lệ!).
  - `prob`: `TP = 160/300` (`Precision = 53.3%`, `$46.88 / TP`).
  - **`prob_x_log1p_amount`**: **`TP = 169/300`** (`Precision = 56.3%`, **`$44.38 / TP`**) — thắng cả 2 công thức còn lại ở mọi ngân sách (`k = 50, 100, 200`).
- **Nguyên nhân gốc:** Phân phối số tiền trong AML trải từ `1e-6` đến `1.046T`. Nhân tuyến tính `p × Amount` khiến một giao dịch hợp lệ `$1.34B` với xác suất `0.04` vẫn đánh bại giao dịch rửa tiền `$50K` với xác suất `0.50`.
- **Cách xử lý:** Dùng `log1p(amount_usd)` để nén đuôi nặng, cân bằng giữa rủi ro xác suất và quy mô dòng tiền; giữ bảng so sánh đủ 3 công thức để báo cáo minh bạch trong UI Streamlit (Mốc 5).
- **Bài học DS / Góc nhìn phỏng vấn:** Trong dữ liệu tài chính heavy-tailed, nhân trực tiếp xác suất với raw value luôn bị outlier chi phối hàng đợi điều tra viên. Hàm nén `log1p` giải quyết triệt để vấn đề này.

---

## Nhật ký các mốc tiếp theo *(sẽ cập nhật khi hoàn thành từng mốc)*

- **Mốc 3 (Directed Multigraph GNN + Fusion + 8-Typology Comparison):**
  ### 3.1. Xung đột `torch 2.16.0+cpu` vs `torch_geometric 2.8.1` (`torch.jit.script`)
  - **Hiện tượng:** Khi cài `torch` bản mới nhất (`2.16.0+cpu`) cùng `torch_geometric 2.8.1`, lệnh `from torch_geometric.nn import GINEConv` crash ngay tại import time với `AttributeError: module 'torch.jit' has no attribute 'script'`.
  - **Nguyên nhân gốc:** `torch 2.16` đã gỡ `torch.jit.script`, trong khi `torch_geometric 2.8.1` vẫn gọi `torch.jit.script(SelectOutput)` khi khởi tạo module.
  - **Cách xử lý:** Pin `torch==2.6.0+cpu` cục bộ trong `env/` và pin `torch>=2.2,<2.10` / `torch-geometric>=2.5,<2.9` trong Modal image ([train_gnn.py](file:///d:/Self_Projects/Fraud-detection/modal_jobs/train_gnn.py)).
  - **Bài học DS / Góc nhìn phỏng vấn:** Luôn **khóa dải phiên bản tương thích** giữa PyTorch và các thư viện hệ sinh thái (PyG, vLLM, TensorRT) trên cả local lẫn Dockerfile/Modal image để tránh gãy build khi CI cài bản mới nhất.

  ### 3.2. Thiết kế Directed Multigraph & Disjoint Causal Sampling
  - **Hiện tượng:** Đồ thị tài chính có `481K` self-loop `Reinvestment` (`0%` laundering), super-hub `2-hop` tới `297K` cạnh, `30,470` ngân hàng duy nhất và nhiều giao dịch trùng phút.
  - **Nguyên nhân gốc:** Nếu nhét toàn bộ đồ thị vào `LinkNeighborLoader` mặc định (`<= t`, không `disjoint`), sẽ rò rỉ cạnh cùng phút/tương lai giữa các target khác timestamp trong cùng mini-batch, OOM vì super-hub và phình chiều nếu one-hot `Bank_ID`.
  - **Cách xử lý:** Tách rõ **target edges** (giữ 100%, gồm `11` ca `ACH` self-loop) và **message-passing edges** (loại toàn bộ self-loop, thêm reverse edge mang cờ `is_reverse=1.0`, chia sẻ `orig_tx_id` để phục vụ Mốc 4 Explainer); dùng `nn.Embedding` nhỏ cho `Bank_ID` (`0 = UNKNOWN`); viết `CausalTemporalSampler` CSR + `searchsorted` (`O(log D)`) với fanout cap ưu tiên cạnh mới nhất + **disjoint subgraph packing** đảm bảo cô lập tuyệt đối giữa các target trong mini-batch.
  - **Kết quả smoke-test (`6.24s` CPU, `23/23` pytest pass):** `loss: 1.2568 → 0.2519`, `val_pr_auc = 1.0000`, `Platt` được chọn mặc định (`prefer_monotonic_platt`), `Fusion` và bảng so sánh 1-1 `XGBoost vs GNN vs Fusion` hoạt động trơn tru.

- **Mốc 3.5 (Chạy thật `HI-Small` trên Modal L4 GPU — `1,780.98s` ~29.7 phút):**
  ### 3.3. Bẫy double-skewing (`negative sampling` + `pos_weight`) & ảo giác `PR-AUC` trên Val downsample
  - **Hiện tượng:** Trên monitor Val downsample (`1,083` pos / `50,000` neg), `val_pr_auc` tăng đẹp **`0.0338 → 0.2862`**, nhưng khi chấm full `Val` (`1,015,633` dòng) và full `Test` (`1,015,418` dòng), `GNN PR-AUC` chỉ đạt **`0.0249` (Val) / `0.0202` (Test)** (`ROC-AUC = 0.8910`). Trong khi `raw GNN` đẩy `260K` giao dịch bình thường lên vùng xác suất `0.9–1.0` (`mean_pred = 0.937`, `Brier raw = 0.529`!).
  - **Nguyên nhân gốc:**
    1. **Double-skewing imbalance:** Đã negative-sample `20:1` lại còn đặt `pos_weight = 50` → trọng số hiệu dụng bị nhân lên ~`1,000×` khiến logit bị đẩy quá cao.
    2. **Ảo giác PR-AUC khi downsample Val:** `PR-AUC` phụ thuộc chặt vào tỷ lệ lớp nền (base rate). Giảm mẫu âm 20× làm `PR-AUC` phóng đại **>11×** (`0.2862` vs `0.0249`).
    3. **Thiếu đặc trưng đầu vào:** GNN thuần khởi tạo node bằng `ones(V, 1)` + `Bank_ID` emb và nén `payment_format` thành **1 scalar duy nhất** (thay vì embedding/one-hot + causal velocity/degree như XGBoost có `33` features).
  - **Kết quả đối chứng 1-1 trên Test thật (`1,015,418` dòng, `1,143` pos):**
    - `XGBoost` (M2.5): `PR-AUC = 0.2307` (artifact `isotonic`) / **`0.2533`** (`platt`), `non-ACH = 0.0056`, `k=100 Precision = 56.33%` (`$44.38/TP`).
    - `GNN` (standalone, L4 GPU): `PR-AUC = 0.0202` (`ROC-AUC = 0.8910`), `ACH = 0.0366`, `non-ACH = 0.0005`, `k=100 Precision = 4.67%` (`$535.71/TP`), nhưng toàn bộ `14` TP ở top-k tập trung vào pattern đa bước (`GATHER-SCATTER: 5, SCATTER-GATHER: 4, CYCLE: 2, BIPARTITE: 1, STACK: 1`).
    - `Fusion` (`w_xgb = +1.125`, `w_gnn = -0.055`, fit trên Val): Val `PR-AUC = 0.2666` (thắng XGBoost `0.2585` trên Val), Test `PR-AUC = 0.2322` (`+0.0015` vs XGBoost `isotonic` `0.2307`, vẫn thấp hơn XGBoost `platt` `0.2533`).
  - **Bài học DS / Góc nhìn phỏng vấn:** (1) Không bao giờ báo cáo `PR-AUC` trên tập Val đã negative-sample; (2) không chồng `pos_weight` cao lên trên negative sampling; (3) trọng số Fusion âm (`w_gnn = -0.055`) là tín hiệu trung thực để biết GNN thuần chưa đủ mạnh — hướng nâng cấp chuẩn công nghiệp là **Hybrid Graph+Tabular GNN** (cấp embedding categorical cho `payment_format`/`currency` + node velocity features + tắt double-skewing).

## Mốc 4 — GNNExplainer, Fidelity và nhận diện typology

- **Hiện tượng.** Trên top 100 Test alerts của Mốc 3.5, xóa toàn bộ lịch sử làm điểm GNN trung bình giảm từ `0.9940` xuống `0.7511` ở ACH (67 giao dịch) và từ `0.9932` xuống `0.7182` ở non-ACH (33 giao dịch). So với xóa ngẫu nhiên, xóa các giao dịch Explainer chọn có mức sụt giảm lớn hơn ở cả ba mức `k = 5, 10, 20` trong nhóm ACH. Ở non-ACH, khoảng tin cậy 95% của chênh lệch chỉ nằm hoàn toàn trên 0 tại `k = 20`. Trên 40 giao dịch có nhãn mẫu, detector khớp `6/40` (`15%`), gồm `GATHER-SCATTER 4/5`, `SCATTER-GATHER 1/5` và `STACK 1/5`. Tính trên các typology detector có quy tắc, mức khớp là `6/35` (`17.1%`).
- **Nguyên nhân gốc.** Hai cạnh message passing forward và reverse có thể biểu diễn cùng một giao dịch, nên mask theo từng cạnh có thể đếm trùng chứng cứ. Điểm sigmoid của top alerts tập trung sát 1, làm mức thay đổi xác suất nhỏ dù logit có thể đổi rõ. Typology trong `Patterns.txt` được gán từ cả chuỗi giao dịch, trong khi Explainer chỉ dùng tiền tố lịch sử của từng cảnh báo. Fanout 2-hop và giới hạn top 20 có thể giữ thiếu cạnh để hình thành một motif.
- **Cách xử lý.** Dùng `CausalTemporalSampler` với đồng thời `edge.ts_epoch < target.ts_epoch` và `edge.tx_seq < target.tx_seq`. Tối ưu một mask trên thông điệp cho từng `orig_tx_id`, rồi xóa hoặc giữ tất cả các hướng đã được sampler lấy cho giao dịch đó. Tính `Fidelity+ = p(full) − p(delete)` và `Fidelity− = p(full) − p(retain)` bằng sigmoid thô, kèm logit, đối chứng 20 lượt xóa ngẫu nhiên cùng số giao dịch và bootstrap cặp theo cảnh báo. Chạy hoàn toàn trên CPU với `torch 2.6.0+cpu` và `PyG 2.8.1`. Mẫu đánh giá gồm top 100 theo `p_cal × log1p(amount_usd)` và phần bổ sung lấy 5 giao dịch theo mỗi typology, cho tổng cộng 139 giao dịch duy nhất. Bỏ qua xếp hạng cho target self-loop và lịch sử rỗng. Trả hướng, số tiền USD và định dạng thanh toán từ giao dịch gốc, với `relative_time_delta = log1p(số giây)` và thêm số giây thô cho SAR Copilot. Kết quả nằm trong [summary.json](../reports/v2/m4_explainability/summary.json) và [sample_explanations.json](../reports/v2/m4_explainability/sample_explanations.json).
- **Bài học DS / Góc nhìn phỏng vấn.** Xóa sạch lịch sử đo mức độ mô hình phụ thuộc vào message passing trong mẫu này. Điểm còn lại đến từ đường chấm điểm giữ nguyên thuộc tính của giao dịch đích và embedding ngân hàng, nên ablation này chưa cô lập được hiệu ứng riêng của `payment_format`. Giữ tập top alerts riêng để đối chiếu với mẫu bổ sung theo typology. Structural Agreement đo mức khớp trên những giao dịch đã gán nhãn, phụ thuộc vào phần cấu trúc quan sát được tại thời điểm cảnh báo. `RANDOM` không có quy tắc motif đặc trưng và được ghi rõ trong mẫu số từ `Patterns.txt`.

## Mốc 5 — SAR Copilot, Exact Tuple-Match và demo triage

- **Hiện tượng.** Jinja và `offline_grounded` đều qua guard trên **24/24** ca Test, gồm 12 ACH và 12 non-ACH. Khi chủ động sửa mã giao dịch, đảo hướng, thổi phồng số tiền hoặc chèn motif, guard từ chối **96/96** bản nháp và pipeline xác minh **96/96** bản fallback. [Benchmark M5](../reports/v2/m5_copilot/summary.json)
- **Nguyên nhân gốc.** Kiểm tra từng ID, tài khoản hoặc số tiền trong một tập giá trị riêng có thể chấp nhận dữ kiện ghép chéo từ các giao dịch khác nhau. Cạnh reverse trong message passing cũng có thể bị đọc nhầm thành một giao dịch thực. Một motif chỉ có ý nghĩa trong giới hạn lịch sử và các witness đã thấy.
- **Cách xử lý.** Nối target của M4 với `p_cal` và hạng theo ngày UTC của toàn bộ Test M3.5. Chuẩn hóa EvidencePack theo `orig_tx_id`, kiểm tra khóa kép thời gian và dùng chiều giao dịch gốc. Guard quét các phần Markdown theo ngữ pháp cho phép, đối chiếu tuple dưới cùng citation `[tx:<id>]` và giới hạn sai số USD ở một cent. Khi draft sai hoặc nhà cung cấp trả lỗi, ghi mã vi phạm, dựng lại bằng template và kiểm định trước khi xuất. Dashboard đọc lại JSON đã xác minh. [Model Card](MODEL_CARD.md) · [SAR mẫu](../reports/v2/m5_copilot/sample_sars/tx_4745570.md)
- **Bài học DS / Góc nhìn phỏng vấn.** Đo riêng tỷ lệ qua guard ngay lần đầu và tỷ lệ giao bản nháp đã kiểm định sau fallback. Benchmark offline đo độ bám bằng chứng của định dạng và khả năng phát hiện bốn nhóm lỗi mô phỏng. Chất lượng của nhà cung cấp API cần đánh giá riêng trên tập kiểm thử phù hợp. Typology, Fidelity và điểm GNN là tài liệu hỗ trợ triage, còn kết luận và quyết định xử lý thuộc về điều tra viên.

