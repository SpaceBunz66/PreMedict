# Kế hoạch tối ưu tốc độ và hiệu năng

Lập ngày 03/12/2026, sau khi quản lý review và đề xuất viết lại API bằng Rust để gọi API nhanh hơn. Quản lý chưa nói rõ phần nào chậm, nên P0 đo toàn bộ hành trình: từng request, nhiều request cùng lúc, lúc pod khởi động, bước làm mới hằng ngày và đọc DB, rồi so với service Prophet cũ.

Kế hoạch này tách riêng khỏi phần model: không đổi model, feature hay kết quả dự báo; mọi thay đổi phải cho ra đúng các số như trước.

## 1. Kết luận

> **Đính chính 07/12/2026:** 24 phút đọc DB (và 26 phút khởi động pod) đo từ máy dev qua VPN, phần lớn là **tải dữ liệu qua VPN**, không phải DB chậm. Chính DB chỉ cần 14 s cho năm 2024 và 32 s cho năm 2025 (mục 2.5). Những chỗ bên dưới ghi 24 hoặc 26 phút là số của máy dev; số trên pod phải đo lại bằng log `[perf]` trước khi làm P1.2 và P3.1.

> **Đính chính 07/12/2026 (2):** 87 ms mỗi request theo CSYT đo với `attrs['rows']` rỗng. Với dict cỡ thật (10.362 mục) là **426 ms**, vì pandas chép sâu `attrs` ở mỗi phép cắt bảng. Đã sửa cùng P1.1: còn 7,7 ms (mục 7).

**Không nên viết lại service bằng Rust.** Số đo P0 (mục 2) cho thấy chỗ chậm không nằm ở ngôn ngữ:

| Chỗ chậm | Thời gian thực sự nằm ở | Rust có giúp không |
|---|---|---|
| Request theo CSYT: 87 ms; tối đa khoảng 10 request/giây; 16 request cùng lúc thì p95 lên 2,2 s | 77% là một phép so sánh chuỗi trên toàn bộ 2 triệu dòng dự báo, chỉ để tìm 600 dòng của một CSYT | Không. Đánh chỉ mục sẵn trong Python là bỏ được phần này (P1) |
| **Khoảng 26 phút không có dự báo** mỗi khi pod khởi động hoặc deploy | phải chờ đọc DB 24 phút (mục 2.5) rồi tính 97 s | Không. Đây là lỗi thiết kế lúc khởi động (P1) |
| Bước làm mới hằng ngày: 97 s tính dự báo | 85% là pandas tính trượt theo từng nhóm. LightGBM chỉ chiếm **4,5 s** | Ít. Hai điểm nóng là tính thừa: một hàm bị gọi 2 lần, một hàm tính 450 ngày để lấy 1 ngày (P3) |
| **Đọc DB mỗi ngày: 24 phút**, chiếm DB prod suốt khoảng đó | câu GROUP BY chạy trên server DB; năm 2024 tốn 7 phút dù chỉ cần tháng 12/2024 | Không. Phải đọc ít hơn (P3) |

Vì sao không viết lại cả service:
- LightGBM đã là C++; Rust cũng chỉ gọi lại thư viện đó.
- Phần dựng feature lúc dự báo phải giống hệt lúc train. Train, backtest, tune và report đều là Python. Viết lại phần này bằng Rust nghĩa là phải giữ hai bản code; chỉ cần lệch nhau một chút là dự báo sai mà không có lỗi nào báo ra (lệch train/serve).
- Nhóm sẽ phải bảo trì thêm một ngôn ngữ, trong khi mọi chỗ chậm ở trên đều sửa được bằng vài chục dòng Python.

So với service Prophet cũ, service mới đã nhanh hơn nhiều: request theo CSYT 87 ms so với 2,4–3,4 s (mục 2.6). Nếu lời phàn nàn đến từ service cũ, chuyển sang service mới đã giải quyết phần lớn.

## 2. Kết quả P0 (đo 03/12/2026)

### 2.1 Điều kiện đo

- Máy dev Windows, 6 lõi, 16 GB RAM. Snapshot `2026-12-01`, model `model/`, 3.278 CSYT, 1.966.800 dòng dự báo.
- Pod production khác máy dev ở ba điểm: Linux + gunicorn (`-w 1 --threads 4`), `requests.cpu` 500m không giới hạn trên, và mạng tới DB khác. Các số trên pod thật lấy bằng log `[perf]` (mục 6).
- Lệnh đo:
  - `scripts/bench_api.py`: đo request, trong process và qua HTTP;
  - `scripts/profile_refresh.py`: đo bước làm mới và đọc DB.

  Cách chạy ở mục 6.

### 2.2 Request

**Từng endpoint, gọi thẳng app Flask, không qua mạng** (30 lần mỗi endpoint):

| Endpoint | Trung vị | p95 | Response |
|---|---|---|---|
| `GET /health` | 0,2 ms | 0,8 ms | — |
| `POST /predict/ma_csyt` (30 ngày) | 87 ms | 124 ms | 9,9 KB |
| `POST /predict/daterange` theo CSYT | 88 ms | 105 ms | 2,7 KB |
| `POST /predict` cấp tỉnh | 7,4 ms | 8,8 ms | 1,6 KB |
| `POST /predict/daterange` cấp tỉnh | 8,7 ms | 12 ms | 2,9 KB |
| `POST /predict/datamart` mọi tỉnh | 13 ms | 22 ms | 10,4 KB |

**Một request `/predict/ma_csyt` gồm những gì** (cProfile 10 request, 106 ms mỗi request):
- **81 ms (77%):** `fc[fc.csyt_id == csyt_id]` trong `api._series`, so sánh chuỗi trên 2 triệu dòng;
- 16 ms: `production.wide` xoay bảng sang 20 cột;
- khoảng 8 ms: Flask và JSON.

**Qua HTTP với nhiều request cùng lúc** (server werkzeug nhiều luồng chạy trên máy, client ở process riêng, mỗi mức 12 giây, 4 CSYT xoay vòng):

| Endpoint | Cùng lúc | Request/giây | Trung vị | p95 |
|---|---|---|---|---|
| theo CSYT `/predict/ma_csyt` | 1 | 9,7 | 105 ms | 116 ms |
| | 4 | 10,0 | 380 ms | 585 ms |
| | 16 | 9,7 | 1.627 ms | 2.209 ms |
| cấp tỉnh `/predict` | 1 | 46 | 20 ms | 33 ms |
| | 4 | 94 | 42 ms | 60 ms |
| | 16 | 93 | 171 ms | 206 ms |

Thêm luồng không làm tăng số request xử lý được mỗi giây. Phần việc của request là code Python giữ GIL, nên các luồng phải chạy lần lượt. Một trang gọi vài CSYT cùng lúc, hoặc vài người dùng cùng mở trang, sẽ phải xếp hàng: 16 request cùng lúc thì mỗi request chờ khoảng 2 s. **Đây nhiều khả năng là cái chậm mà người dùng thấy.**

**Trong lúc đang làm mới.** Bước làm mới chạy ở luồng nền trong cùng process, tranh GIL với request. Đo `/predict/ma_csyt`, khoảng 5 request/giây:

| | Trung vị | p95 | Max |
|---|---|---|---|
| bình thường | 82 ms | 85 ms | 86 ms |
| trong 109 s làm mới | 89 ms | 195 ms | 733 ms |

### 2.3 Khởi động pod

Từ lúc process lên tới lúc có dự báo:
- import `forecast_v2.api`: 1,6 s;
- đọc DB: 1.443 s (24 phút);
- tính dự báo: 97 s.

Tổng cộng **khoảng 26 phút**. Trong suốt khoảng đó, mọi endpoint dự báo trả lỗi "Đang chuẩn bị dự báo". `/health` (readinessProbe) vẫn trả ok, nên k8s vẫn chuyển request vào pod. Lần làm mới bị lỗi thì 30 phút sau mới thử lại (`RETRY_SECONDS`); trong 30 phút đó, nếu là pod mới thì vẫn chưa có dự báo nào.

### 2.4 Bước làm mới hằng ngày (không tính đọc DB)

| Bước | 6 luồng | LightGBM 1 luồng | RAM đỉnh tới hết bước |
|---|---|---|---|
| đọc parquet + gộp tỉnh + chọn gốc | 5,6 s | 7,1 s | 2,6 GB |
| `features.table` | 30,2 s | 27,2 s | 2,6 GB |
| `features.fold` | 26,9 s | 31,4 s | 3,7 GB |
| `lgbm.design` (dựng ma trận đầu vào, pandas) | 24,7 s | 26,9 s | 3,9 GB |
| **LightGBM: 3 booster predict** | **4,5 s** | **15,8 s** | 3,9 GB |
| hiệu chỉnh khoảng, mean4, tỉ lệ chỉ tiêu, cấp tỉnh, A91 | 4,9 s | 4,5 s | 3,9 GB |
| **Tổng** | **97 s** | **113 s** | **3,9 GB** |

cProfile chỉ ra hai điểm nóng, cộng lại khoảng 70% thời gian:

1. **`clean.outliers`, khoảng 37%.**
   - Hàm tính median trượt 9 tuần, 2 lần cho mỗi chỉ tiêu, bằng `groupby(csyt, thứ).rolling().median()`: khoảng 23 nghìn nhóm, mỗi nhóm một vòng lặp Python của pandas.
   - Hàm bị gọi **2 lần** mỗi lần làm mới, vì `features.masked_panel` chạy trong cả `features.table` (tới ngày cuối có dữ liệu) và `features.fold` (tới ngày gốc).
2. **`lgbm.origin_features`, khoảng 31%.**
   - Hàm tính lag, trung bình, median và độ lệch chuẩn trượt bằng `groupby().transform(lambda …)`: khoảng 16 nghìn chuỗi × 13 lần gọi, cho **toàn bộ 450 ngày** của mỗi chuỗi.
   - Lúc dự báo, `design` chỉ dùng **1 dòng** mỗi chuỗi (dòng ngày gốc). Lúc train mới cần mọi dòng.

### 2.5 Đọc DB (`extract.run`, như pod: từ năm hiện tại − 2)

Đo từ máy dev ngày 03/12/2026, 16:20–16:44. Kết nối chỉ đọc. Khứ hồi mạng tới DB 11 ms.

| Năm | Dòng | Thời gian |
|---|---|---|
| 2024 | 1.435.086 | 436 s |
| 2025 | 3.293.412 | 784 s |
| 2026 | 3.387.629 | 217 s |
| 2027 (dòng 0 đệm) + danh mục CSYT, tỉnh, A91 | 56.327 | 6 s |
| **Tổng** | 8,2 triệu (parquet 24 MB) | **1.443 s (24 phút)** |

- **Thời gian nằm ở đường truyền VPN, không ở DB** (đo lại 07/12/2026; bản 03/12 kết luận ngược lại là sai). Cho DB chạy đúng câu GROUP BY đó, đổi kết quả ra chữ nhưng chỉ trả về số dòng và số byte:

  | Năm | DB tự làm | Cả lượt đọc từ máy dev (03/12) | Dữ liệu phải tải |
  |---|---|---|---|
  | 2024 | 14 s | 436 s | 86 MB |
  | 2025 | 32 s | 784 s | 198 MB |

  Tải thử 2 MB không đụng bảng nào từ máy dev mất 10–29 s. Đo lần hai cùng ngày, đủ 4 năm như pod: DB tự làm 82 s (2024: 15 s, 2025: 32 s, 2026: 34 s, 2027: 1 s), phải tải 467 MB. Mạng máy dev lúc đó 0,5–0,7 MB/s.
- **Phần lớn năm 2024 là đọc thừa.** Pod đọc từ năm hiện tại − 2 (`since=date.today().year - 2`). Còn `production.forecast` chỉ dùng 730 ngày, tức từ 03/12/2024. Trên DB, đọc đúng 730 ngày mất 66 s thay vì 82 s; chỉ đọc 60 ngày gần nhất mất 9 s.
- **Mỗi ngày đọc lại toàn bộ** 2 năm, dù các ngày cũ không đổi. Chỉ vài ngày cuối là còn được nạp thêm (DB trễ 2–3 ngày, có lỗ nạp theo tỉnh).
- Lần làm mới bị lỗi thì 30 phút sau mới thử lại. Comment "~3 phút" ở `api.RETRY_SECONDS` hợp với số DB tự làm ở trên.

### 2.6 So với service Prophet cũ

Tái hiện phần việc của service cũ (`../test.py`) bằng dữ liệu snapshot, trên cùng máy.

| Request | Service cũ | Service mới |
|---|---|---|
| theo CSYT (CSYT ở phân vị 25, 50, 75 và lớn nhất) | train Prophet cho 8–13 chỉ tiêu khác 0: 2,1–2,8 s CPU, cộng 2 truy vấn DB 0,28–0,63 s từ máy dev (DB tự làm chỉ 0,03 s), **tổng 2,1–3,4 s** | 87 ms |
| cấp tỉnh `/predict` | nạp model `.pkl` rồi predict: 0,12–0,15 s | 7,4 ms |

### 2.7 P0 chưa đo được trên máy dev

- **Số trên pod thật:** gunicorn trên Linux, CPU 500m. Lấy bằng log `[perf]` sau lần deploy tới; không có quyền truy cập cluster từ máy dev.
- **Cách frontend gọi API:** gọi bao nhiêu request cùng lúc mỗi lần mở trang, endpoint nào. Lấy từ log `[perf]`, hoặc hỏi nhóm frontend.
- **`write_db`** trên DB prod: mới đo trên bảng tạm của DB dev/test (mục 2.8). Log `[perf] ghi DB` sẽ có số khi bật `WRITE_DB=1`.

### 2.8 Toàn luồng: đọc DB → nạp → dự báo → lưu DB → đọc lên màn hình (đo 07/12/2026)

**Chạy hằng ngày, cho mọi CSYT.** Đã bỏ phần truyền dữ liệu qua mạng chậm của máy dev ở bước đọc DB.

| Bước | Service mới | Service cũ (Prophet) |
|---|---|---|
| 1. Đọc DB | 82 s (1 lần cho mọi CSYT) | khoảng 6 phút (11.204 cặp tỉnh–CSYT, mỗi cặp 32 ms) |
| 2. Nạp dữ liệu | 25 s | không đáng kể |
| 3. Dự báo | **91 s** (LightGBM 4,5 s, còn lại chủ yếu là dựng feature) | **khoảng 4,9 giờ** (±1,4) |
| 4. Lưu DB | 23 s (98.520 dòng, 198 câu lệnh) | ước 11 phút nếu mỗi câu lệnh 1 ms (672 nghìn câu lệnh) |
| **Tổng** | **khoảng 3,7 phút** | **khoảng 5,2 giờ** |

**Mỗi lần mở màn hình.**

| Phần | Service mới | Service cũ |
|---|---|---|
| 5a. Số thực tế: 8 câu SQL `DTV_DASH_NGAY_*`, tỉnh 40 (lớn nhất) | khoảng 0,8 s | như nhau, không qua service |
| 5b. Dự báo cả tỉnh, 1 chỉ tiêu (`/predict/daterange`) | 8 ms | 0,62 s |
| 5b. Dự báo 1 CSYT, 1 chỉ tiêu (`/predict/daterange`) | 85 ms | 0,35 s |
| 5b. Dự báo 1 CSYT, đủ chỉ tiêu (`/predict/ma_csyt`) | 87 ms | 2,5 s |
| 5c. Đọc bảng `_predict` (1 CSYT / cả tỉnh), từ máy dev | 18 / 29 ms | như nhau |

- **Cập nhật 07/12/2026: DB đã có index `time_id` ở mọi partition** và truy vấn đã dùng: tỉnh 40 còn 39 ms (câu rút gọn, đo trên DB). Đoạn dưới là hiện trạng trước đó.
- **5a chậm vì thiếu index.** SQL lọc theo `ma_tinh` và `time_id`, còn index là `(csyt_id, time_id, ma_huyen, ma_xa)`. Mỗi câu quét cả partition của tỉnh (tỉnh 40: 275 MB, 1,7 triệu dòng để lấy 16 nghìn dòng) bằng 5 tiến trình, mất 80–90 ms trên DB. Chưa thử nhiều người cùng mở. Hướng sửa cần hỏi DBA: thêm index bắt đầu bằng `time_id`; chưa thử.
- **Bảng `_predict` không thấy câu SQL `data_view`, view hay hàm nào trong DB đọc.** Dự báo từ 01/12/2026 chỉ có ở tỉnh 01 (902 CSYT) và 04 (231 CSYT). Người dùng xác nhận 07/12/2026: màn hình lấy dự báo từ bảng này. Cả bảng mới có 11 tỉnh, phần lớn đã cũ (tỉnh 40 tới 25/07/2026, tỉnh 33 tới 14/11/2026).
- Cách đo:
  - Service cũ: mẫu ngẫu nhiên 60 cặp, 33 cặp có số khác 0, ngoại suy cho cả lô chạy tuần tự. Số ở 5b là khi ngày bắt đầu trước hôm nay, lúc đó service cũ train lại ở mỗi request.
  - Bước lưu: bảng tạm trên DB dev/test, cùng cột và index, có sẵn 409 nghìn dòng. Bảng tạm không ghi WAL và không chia partition, nên DB prod có thể chậm hơn.

## 3. Mục tiêu

Đây là đề xuất, cần chốt.

| Chỉ số | Hiện tại (máy dev) | Mục tiêu |
|---|---|---|
| Request theo CSYT, trong server | 87 ms; tối đa khoảng 10 request/giây | < 10 ms; > 100 request/giây |
| p95 khi 16 request cùng lúc | 2,2 s | < 200 ms |
| p95 trong lúc đang làm mới | 195 ms | gần như lúc bình thường |
| Thời gian không có dự báo sau restart hoặc deploy | khoảng 26 phút | 0 |
| Đọc DB mỗi ngày | 24 phút | < 3 phút |
| Bước làm mới (không tính DB) | 97 s, RAM 3,9 GB | < 40 s |

## 4. Các việc, theo thứ tự (đã xếp lại theo P0)

Mỗi việc là một commit hoặc MR riêng, có số đo trước và sau (mục 7), và không đổi kết quả.

### P0. Đo (đã xong trên máy dev; còn số trên pod)

- [x] `scripts/bench_api.py` và `scripts/profile_refresh.py`; `forecast_v2/perf.py` đo RAM đỉnh.
- [x] Log `[perf]` trong API:
  - mỗi request: endpoint, mã trả về, ms, byte (bỏ `/health`);
  - mỗi lần làm mới: giây đọc DB, giây tính dự báo, RAM đỉnh;
  - giây ghi DB.
- [ ] Deploy bản có log `[perf]`, lấy số sau 1–2 ngày (lệnh ở mục 6). Đối chiếu với mục 2.
- [ ] Hỏi quản lý hoặc frontend xem màn hình nào chậm. Chạy `bench_api.py load --url` vào pod thật.

### P1. Đường request (lợi nhiều nhất, rủi ro thấp)

1. **Đánh chỉ mục dự báo.** Đã làm 07/12/2026, đơn giản hơn dự kiến: dự báo vốn sắp theo `csyt_id` nên `api._series` tìm nhị phân, không cần dict; `attrs` tách khỏi bảng dự báo. Phần dưới là đề xuất ban đầu.
   - Sau mỗi lần làm mới, tạo sẵn `dict csyt_id → bảng dự báo của CSYT đó`, và `dict ma_tinh → bảng tỉnh`. `_series`, `_province_daily` và `predict_datamart_csyt_all` chỉ còn tra dict.
   - Bỏ được 81 ms (77%) của mỗi request, nên số request xử lý được mỗi giây tăng tương ứng.
   - Nếu cần thêm: tạo sẵn bảng 20 cột (`production.wide`) cho mỗi CSYT, bỏ thêm 16 ms.
2. **Không còn khoảng trống khi khởi động.** Chọn một trong hai cách:
   - (a) Thêm `/ready`, trả 503 khi chưa có dự báo. readinessProbe trỏ vào `/ready`, livenessProbe giữ `/health`. Deployment dùng `RollingUpdate` với `maxUnavailable: 0`, để pod cũ phục vụ tới khi pod mới có dự báo. Không đổi code dự báo.
     - Pod mới cần khoảng 26 phút mới sẵn sàng, nên phải tăng `progressDeadlineSeconds` (mặc định 600 s) lên khoảng 3600. Nếu không, k8s báo rollout thất bại dù nó vẫn đang chạy.
     - Việc cần làm: xem strategy của deployment `python-ai-predict` đang chạy.
     - Cách này không giúp khi pod bị restart mà không có pod cũ chạy song song (pod chết, node hỏng).
   - (b) Lưu snapshot và bản dự báo mới nhất ra volume (PVC, khoảng 50 MB) để pod mới nạp ngay khi lên. Cách này cần thêm một PVC trong k8s, và là điều kiện để làm P3.1(b).
   - Khuyến nghị: làm (a) trước vì nhanh, rồi làm (b) cùng với P3.1.
3. **Nghiệm thu:**
   - response JSON của khoảng 50 CSYT, mọi tỉnh, mọi endpoint chỉ đọc phải giống hệt trước khi sửa;
   - `bench_api.py inproc` và `load` cho số mới;
   - `pytest` pass.

### P2. Tách bước làm mới khỏi process phục vụ request

- Chạy `_refresh` trong process con (`multiprocessing`; kết quả trả về qua file parquet), để request không tranh GIL nữa và bỏ được p95 195 ms / max 733 ms.
- Làm sau P3 và chỉ khi còn cần: nếu P3 rút bước làm mới xuống khoảng 30 s, có thể không cần tách nữa.

### P3. Tăng tốc bước làm mới

**Đã làm 07/12/2026** (số ở mục 7; các mục 2 và 3 bên dưới chỉ làm tiếp nếu còn cần):
- `clean.rolling_within`: tính trượt theo nhóm bằng một lần gọi Cython cho cả bảng, dùng trong `clean.outliers` và `lgbm.origin_features`. Dự báo giống hệt từng bit.
- `production.write_db`: dựng CSV trước khi mở kết nối, `COPY` vào bảng tạm, rồi mới khóa và chạy một câu DELETE, một câu INSERT.

Xếp theo mức lợi đo được:
1. **Đọc DB ít hơn (24 phút):**
   - (a) **Lọc theo ngày thay vì theo năm.** Chỉ đọc từ hôm nay − 730 ngày, đúng như `production.forecast` dùng, thay vì từ ngày 01/01 của năm hiện tại − 2. Dự kiến bỏ được phần lớn 436 s của năm 2024.
     - Phải kiểm tra trước bằng `EXPLAIN` (chỉ đọc): bảng chia partition theo `ma_tinh` chứ không theo thời gian, nên lọc khoảng ngày hẹp hơn chưa chắc nhanh hơn tương ứng.
     - Sửa khoảng 3 dòng trong `extract.run` và `api._refresh`.
   - (b) **Chỉ đọc phần mới.** Giữ snapshot trên volume (P1.2 b). Mỗi ngày chỉ đọc lại khoảng 60 ngày gần nhất, đủ phủ các ngày nạp trễ và lỗ nạp theo tỉnh, rồi ghép với phần cũ.
     - Dự kiến 24 phút còn khoảng 1–3 phút, và DB prod không còn phải chạy GROUP BY 2 năm mỗi ngày.
     - Phải chứng minh snapshot ghép giống hệt snapshot đọc đầy đủ cùng ngày: so từng dòng.
     - Rủi ro: dữ liệu cũ hơn 60 ngày bị nạp lại hoặc sửa trong DB thì sẽ không cập nhật. Đọc đầy đủ mỗi tuần một lần để chặn rủi ro này.
   - (c) Hỏi DBA: index trên `time_id` có dùng được cho truy vấn này không, và vì sao năm 2025 chậm gấp 3,6 lần năm 2026 dù số dòng gần bằng nhau.
2. **`origin_features` chỉ tính ở dòng cần dùng.** Khi dự báo (`train_ids=[]`), chỉ tính feature trượt cho dòng ngày gốc của mỗi chuỗi, thay vì 450 ngày. Dự kiến khoảng 25–35 s còn dưới 2 s. Kết quả phải khớp từng giá trị với bản cũ trên dòng gốc (`assert_frame_equal`). Đường train giữ nguyên.
3. **`clean.outliers`:**
   - Không tính lại hai lần: `masked_panel` của `table` và của `fold` khác nhau ngày `end`. Cần xem có dùng chung được phần trước ngày gốc không; median dùng cửa sổ giữa (`center=True`) nên các ngày sát `end` sẽ khác.
   - Vector hóa median trượt theo nhóm (numpy `sliding_window_view` trên mảng đã sắp theo nhóm).
   - Dự kiến khoảng 35 s còn vài giây. Mask phải khớp từng giá trị.
4. **LightGBM:** đặt `num_threads` theo số CPU thật của pod. Chỉ 4,5–16 s nên để sau cùng.

### P4. Rust hoặc biên dịch

Chỉ khi làm xong P1–P3 mà vẫn còn một hàm thuần CPU, đã đo rõ là điểm nóng và không vector hóa được. Khi đó chỉ viết riêng hàm đó (PyO3, hoặc polars vốn đã viết bằng Rust), không viết lại service.

## 5. Nghiệm thu chung

- Ghi số trước và sau của mỗi việc vào mục 7, cùng máy, cùng snapshot, cùng model.
- Dự báo phải khớp `forecast.csv` của bản trước (sai số float ≤ 1e-6). Response API phải giống hệt.
- Test hiện có phải pass. Code mới có logic rẽ nhánh thì kèm test nhỏ.

## 6. Lệnh đo

Chạy trong `forecast_v2/`, PowerShell: `$env:PYTHONPATH="src"`.

```powershell
# Bước làm mới từ snapshot có sẵn; lưu dự báo làm đầu vào cho bench_api
python scripts/profile_refresh.py --snapshot 2026-12-01 --save runs/perf/forecast.csv [--cprofile 25] [--threads 1]
# Đọc DB như pod (chỉ đọc; ghi vào runs/perf/, không ghi vào data/) rồi làm mới
python scripts/profile_refresh.py --extract
# Request: trong process, cProfile, và trong lúc đang làm mới
python scripts/bench_api.py inproc --forecast runs/perf/forecast.csv --profile --refresh 2026-12-01
# Qua HTTP: chạy server trên máy, rồi ở cửa sổ khác gửi nhiều request cùng lúc
python scripts/bench_api.py serve --forecast runs/perf/forecast.csv
python scripts/bench_api.py load --url http://127.0.0.1:5055 --csyt 24:27124,25:25241,86:83702,75:75009
# Pod thật hoặc service cũ: cùng lệnh load với URL của service; service cũ để --concurrency 1
```

Số trên pod (sau khi deploy bản có log `[perf]`):

```powershell
kubectl -n dms-pm1-v20 logs deploy/<tên deployment> --since=24h | Select-String "\[perf\]"
```

## 7. Nhật ký số đo

| Ngày | Việc | Trước | Sau |
|---|---|---|---|
| 03/12/2026 | P0: đo hiện trạng (mục 2) | — | — |
| 07/12/2026 | Đo lại đọc DB, tách việc của DB khỏi tải mạng (mục 2.5) | kết luận "24 phút do DB" | DB 14–32 s mỗi năm dữ liệu, còn lại là VPN |
| 07/12/2026 | Đo toàn luồng, so với service cũ (mục 2.8) | — | mới khoảng 3,7 phút, cũ khoảng 5,2 giờ (không tính mạng máy dev) |
| 07/12/2026 | P3: tính trượt theo nhóm một lần gọi (snapshot 03/12, không tính DB) | 95 s | 58 s |
| 07/12/2026 | `write_db` dùng COPY, 98.520 dòng, bảng tạm trên DB dev/test: thời gian giữ kết nối | 24–27 s | 3,8 s (giữ khóa 0,8 s) |
| 07/12/2026 | P1.1: tìm nhị phân theo `csyt_id`, tách `attrs` khỏi bảng dự báo; `/predict/ma_csyt`, 60 CSYT, `rows` cỡ thật, response giống hệt | 426 ms | 7,7 ms |
| 07/12/2026 | Như trên, qua HTTP, 16 request cùng lúc (trước: đo với `rows` rỗng) | 9,7 request/giây, p95 2.209 ms | 76 request/giây, p95 279 ms |
| 08/12/2026 | Chạy image trong container 6 GB RAM, snapshot 07/12: tính dự báo; `/predict/ma_csyt` 16 request cùng lúc (README mục 10, Tốc độ và tài nguyên) | — | 6 CPU: 53 s, 45 request/giây; 0,5 CPU: 118 s, 16 request/giây; RAM đỉnh 4,5 GB |
| 09/12/2026 | `_refresh` trả bộ nhớ thừa cho hệ điều hành (`malloc_trim`); container 6 GB RAM, 6 CPU, snapshot 07/12, không đọc DB: RAM đỉnh sau 9 lần làm mới trong cùng process | 5,8 GB | 4,9 GB |
| 11/12/2026 | Giảm RAM cho pod giới hạn 2 GB: đọc bỏ dòng toàn 0, dựng feature và dự báo theo lô 700 CSYT, tra mask theo vị trí thay merge, feature gốc chỉ cho dòng gốc, `extract` ghi parquet từng đoạn qua `BytesIO`, Arrow dùng malloc hệ thống. Container 2 GB, 6 CPU, `extract.run` phát lại snapshot 07/12: RAM đỉnh qua 8 lần làm mới; dự báo giống hệt | 4,9 GB (sau 9 lần, chưa gồm `extract`) | 1,7 GB; dự báo 41–45 s, 0,5 CPU 106 s |
