# forecast_v2: dự báo lượt khám 30 ngày cho cơ sở y tế

Service dự báo số lượt khám chữa bệnh 30 ngày tới cho từng cơ sở y tế (CSYT) bằng model **LightGBM**. Dự án gồm:
- **Service** (API Flask, chạy trên k8s): mỗi ngày tự đọc DB, dự báo cho mọi CSYT, trả qua API và ghi vào bảng dự báo.
- **Job cập nhật model** đầu mỗi tháng: refit model đang dùng bằng 30 ngày số mới (pod 2 GB không đủ để train lại từ đầu) và chấm lại tháng vừa qua; điểm và cảnh báo xem ở `GET /model`.
- **Công cụ phát triển:** lấy dữ liệu, làm sạch, train, chấm điểm và so sánh model.

Mỗi dự báo gồm 3 con số: `q50` là con số chính; `q10` và `q90` là cận dưới và cận trên, khoảng giữa chứa số thật khoảng 80% số lần.

Sai số trên tập test (WAPE: tổng sai số chia cho tổng số thật, càng nhỏ càng tốt):

| Model | WAPE test |
|---|---|
| **LightGBM (đang dùng)** | **0,262** |
| Prophet (service trước đây, đã bỏ) | 0,425 |

Chi tiết: [`docs/report_summary.md`](docs/report_summary.md).

> **An toàn DB:** mặc định dự án chỉ **đọc** DB, mọi kết nối đọc mở ở chế độ READ ONLY. Chỉ khi đặt `WRITE_DB=1`, service mới ghi vào hai bảng: `hoc.dtm_hoc_kcb_theo_ngay_predict` và `hoc.ai_prediction_logs`. Service không bao giờ ghi vào bảng số thật.

**Bạn cần gì thì đọc mục đó:**

| Bạn muốn | Đọc |
|---|---|
| Hiểu dự báo được tính thế nào | [Cách hoạt động](#cách-hoạt-động) |
| Gọi API | [API](#api) |
| Deploy, bật ghi DB, theo dõi service | [Mục 10](#10-deploy-lên-k8s) |
| Cài đặt và train trên máy mình | Mục 1–4 |
| Tra lỗi | [Mục 9](#9-lỗi-thường-gặp) |

## Cách hoạt động

Có hai việc tách biệt. **Train** là dạy model từ dữ liệu cũ, mỗi tháng một lần. **Dự báo** là dùng model có sẵn với số liệu mới, mỗi ngày một lần, không train lại.

### Job dự báo hằng ngày

```
Sang ngày mới, k8s gọi /health  →  job tự bắt đầu ở luồng nền
  ↓
[1] Đọc DB       hoc.dtm_hoc_kcb_theo_ngay, hơn 2 năm gần nhất           ~1,5–2 phút
  ↓
[2] Chọn gốc     ngày cuối đã nạp đủ số (DB thường trễ khoảng 2 ngày)
  ↓
[3] Làm sạch     bỏ ngày thiếu số hoặc bất thường, tạo feature           ~1–2 phút (cả 2–4)
  ↓
[4] Dự báo       30 ngày × 20 chỉ tiêu cho khoảng 3.300 CSYT
  ↓
[5] Giữ trong bộ nhớ  →  API trả JSON
  ↓
[6] Ghi DB       hoc.dtm_hoc_kcb_theo_ngay_predict (chỉ khi WRITE_DB=1)  vài giây
```

Lỗi ở bước 1–4: API vẫn trả dự báo lần trước, 30 phút sau chạy lại. Lỗi ở bước 6: 30 phút sau chỉ ghi lại, không tính lại.

Service dừng ở bước ghi DB. Màn hình hiển thị là của hệ thống khác, đọc từ bảng dự báo.

### Mỗi con số được tính thế nào

| Trường hợp | Cách tính |
|---|---|
| 5 chỉ tiêu chính (`tong`, `luot_kham`, `ngoai_tru`, `noi_tru`, `cap_cuu`) của CSYT trong `model/static.csv` (2.791 CSYT), khi chỉ tiêu đó đủ lớn | LightGBM |
| Các chỉ tiêu còn lại của những CSYT đó (BHYT, vào/ra viện, tai nạn…) | dự báo `tong` × tỉ lệ chỉ tiêu/`tong` trong 28 ngày có số gần nhất (bỏ qua ngày mất số). `luot_ra` luôn bằng `tong` trong DB nên dự báo cũng bằng; `luot_vao` khoảng 0,98 × `tong` |
| CSYT nhỏ hoặc mới, ngoài `static.csv` (khoảng 500) | mean4: trung bình 4 ngày cùng thứ gần nhất |
| Cấp tỉnh | tổng dự báo các CSYT trong tỉnh |
| A91 (sốt xuất huyết, theo tháng) | trung bình cùng tháng của 3 năm trước |

CSYT ngoài `static.csv` không có lượt khám nào trong 28 ngày tới gốc thì không có dự báo. CSYT trong `static.csv` mất số (thường do lỗi nạp dữ liệu cả tỉnh) vẫn được LightGBM dự báo theo mức trước đó, kể cả các chỉ tiêu suy ra, tới lần train lại từ đầu kế tiếp (làm tay), lần đó bỏ CSYT mất số quá 30 ngày. Job cập nhật hằng tháng giữ nguyên `static.csv`.

LightGBM nhìn vào các gợi ý (feature): số lượt những ngày gần đây, thứ trong tuần, lễ, Tết, âm lịch, cùng thời điểm năm trước, tuyến, hạng và vị trí CSYT. Model đoán "gấp mấy lần mức bình thường của CSYT" nên dùng chung được cho CSYT lớn và nhỏ.

### Train

```
extract → quality → facilities → features → backtest → calibrate → train-final
lấy DB    chọn CSYT  thông tin    tạo        chấm       chỉnh       train trên
          để học     CSYT         feature    model      khoảng      toàn bộ dữ liệu
```

Job hằng tháng không chạy lại các bước này: nó chỉ refit model đang dùng bằng 30 ngày số mới (mục 10, Cập nhật model hằng tháng). Train lại từ đầu thì chạy tay từng bước: mục 4.

## Thuật ngữ

| Từ | Nghĩa |
|---|---|
| CSYT | cơ sở y tế (bệnh viện, trung tâm y tế…), mã `csyt_id` |
| chuỗi | một CSYT × một chỉ tiêu, ví dụ `01009 \| tong` |
| snapshot | bản dữ liệu lấy từ DB vào một ngày, nằm ở `data/<YYYY-MM-DD>/` |
| tập chặt | các CSYT có dữ liệu đủ sạch để train, chọn ở bước `quality` (hiện 335 CSYT) |
| backtest | giả vờ đang ở một ngày trong quá khứ (gọi là *gốc*), dự báo 30 ngày sau đó rồi so với số thật; dùng để chấm model |
| validation / test | các gốc dùng để chỉnh tham số / các gốc chỉ dùng để chấm lần cuối (`configs/base.yaml`, mục `backtest`) |
| artifact | model đã train cùng file dự báo, nằm ở `artifacts/lgbm/<giờ>/` |
| gốc dự báo | ngày cuối có số liệu dùng được; dự báo bắt đầu từ ngày hôm sau |
| WAPE | tổng sai số chia cho tổng số thật; 0,26 nghĩa là cứ 100 lượt khám thì lệch khoảng 26 |

## 1. Chuẩn bị

- **Máy:** Windows 10 (đã dùng thực tế) hoặc Linux. RAM **16 GB** nếu chạy backtest hoặc train-final; lúc cao nhất dùng khoảng 7–8,5 GB. Ổ đĩa trống khoảng 2 GB.
- **Python 3.11:** đã kiểm tra với 3.11.1, các bản mới hơn chưa thử. Kiểm tra bằng `python --version`.
- **Git:** để tải code.
- **Quyền đọc DB:** host, port, tên DB, tài khoản chỉ đọc. Xin người quản lý dự án. Nếu DB nằm trong mạng nội bộ thì phải **bật VPN** trước khi chạy.
- *(Không bắt buộc)* Tài khoản [Copernicus CDS](https://cds.climate.copernicus.eu) và file `~/.cdsapirc`, chỉ cần nếu muốn chạy lại phần khí tượng ERA5 cho báo cáo. Production không dùng ERA5.

## 2. Cài đặt

Chạy trong PowerShell (Windows). Trên Linux/macOS, thay `.venv-ml\Scripts\Activate.ps1` bằng `source .venv-ml/bin/activate`.

```powershell
git clone https://github.com/SpaceBunz66/PreMedict.git forecast_v2
cd forecast_v2
python -m venv .venv-ml                    # tạo môi trường Python riêng cho dự án
.venv-ml\Scripts\Activate.ps1              # bật môi trường; đầu dòng lệnh sẽ hiện (.venv-ml)
python -m pip install -r requirements-ml.txt
python -m pip install -e .                 # cài gói forecast_v2 từ thư mục src/
```

- Nếu PowerShell báo lỗi *running scripts is disabled* khi bật môi trường, chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` một lần rồi bật lại.
- Mỗi lần mở terminal mới, phải `cd` vào thư mục dự án và bật lại môi trường (dòng `Activate.ps1`). Mọi lệnh bên dưới đều chạy từ thư mục `forecast_v2/` với môi trường đã bật.
- Bước cài mất vài phút vì `requirements-ml.txt` có cả `prophet`. Gói này chỉ dùng cho model so sánh trong báo cáo, nhưng test và backtest cần nó.

Kiểm tra cài đặt bằng cách chạy test. Lệnh này không cần DB, test kết nối DB sẽ tự bỏ qua nếu không vào được.

```powershell
python -m pytest -q                        # ~20 giây; kết quả đúng: "77 passed" (hoặc vài "skipped" nếu không vào được DB)
```

## 3. Khai báo kết nối DB

Copy file mẫu thành `.env` rồi điền thông tin DB vào:

```powershell
copy .env.example .env
notepad .env
```

```
DB_HOST=...
DB_PORT=5432
DB_NAME=...
DB_USER=...
DB_PASSWORD=...
```

`.env` đã nằm trong `.gitignore`. **Không bao giờ commit file này**, vì repo là public. Muốn đọc một DB khác, tạo thêm file `.env.<tên>` và chạy `extract --env .env.<tên> --snapshot <tên>`.

Kiểm tra mạng tới DB (Windows). Nếu ra `TcpTestSucceeded : False` thì bật VPN rồi thử lại.

```powershell
Test-NetConnection <DB_HOST> -Port <DB_PORT>
```

## 4. Chạy từ đầu tới khi có dự báo

Mọi lệnh có dạng `python -m forecast_v2.cli <lệnh>`. Thứ tự các bước:

```
extract → quality → facilities → features → backtest → calibrate → train-final
 lấy DB    chọn CSYT   thông tin CSYT  bảng feature  chấm model   chỉnh khoảng   model + dự báo
```

| Bước | Lệnh | Làm gì | Tạo ra | Thời gian |
|---|---|---|---|---|
| 1 | `extract` | đọc DB (chỉ đọc), mỗi năm một file | `data/<hôm nay>/daily_*.parquet`, `facilities.parquet` | 3–20 phút |
| 2 | `quality --snapshot <ngày>` | làm sạch, chọn tập chặt theo ngưỡng ở mục `quality` của config | `quality_report.parquet` | vài phút |
| 3 | `facilities --snapshot <ngày>` | tuyến, hạng, tọa độ CSYT | `facilities_static.parquet` | < 1 phút |
| 4 | `features --snapshot <ngày>` | ghép lịch lễ, Tết, âm lịch, độ trễ… thành bảng train | `features.parquet` | vài phút |
| 5 | `backtest --models snaive7,mean4,lgbm --snapshot <ngày>` | chấm model trên 8 gốc validation/test | `runs/<giờ>_<model>/metrics.md` | ~1,5 giờ |
| 6 | `calibrate --models lgbm` | chỉnh độ rộng q10–q90 cho đúng 80% | `interval_factors_lgbm.csv` trong run ở bước 5 | < 1 phút |
| 7 | `train-final --models lgbm --snapshot <ngày>` | train trên toàn bộ dữ liệu, dự báo 30 ngày sau ngày cuối có số | `artifacts/lgbm/<giờ>/` | ~17 phút |

`<ngày>` là tên thư mục snapshot mà bước 1 vừa tạo, ví dụ `2026-12-01`.

Ví dụ một lượt đầy đủ:

```powershell
python -m forecast_v2.cli extract
python -m forecast_v2.cli quality     --snapshot 2026-12-01
python -m forecast_v2.cli facilities  --snapshot 2026-12-01
python -m forecast_v2.cli features    --snapshot 2026-12-01
python -m forecast_v2.cli backtest    --snapshot 2026-12-01 --models snaive7,mean4,lgbm --smoke   # chạy thử ~vài phút
python -m forecast_v2.cli backtest    --snapshot 2026-12-01 --models snaive7,mean4,lgbm
python -m forecast_v2.cli calibrate   --models lgbm
python -m forecast_v2.cli train-final --snapshot 2026-12-01 --models lgbm
```

Một số điều cần biết:
- **Luôn ghi `--snapshot`.** Nếu bỏ, lệnh tự chọn snapshot mới nhất trong `data/`, mà snapshot đó có thể mới chạy `extract`, chưa có các file của bước sau, nên sẽ báo thiếu file.
- `--smoke` chạy nhanh trên 20 CSYT, 2 chỉ tiêu, 1 gốc để kiểm tra mọi thứ chạy được. Run smoke không được `calibrate`/`train-final` dùng.
- Bước 5 có thể thêm `prophet_prod` (Prophet của service trước đây) và `prophet_clean` vào `--models` để so sánh, mất thêm khoảng 10 phút.
- Nếu **chỉ cập nhật dữ liệu mới**, không đổi config hay code, có thể bỏ bước 5–6. Khi đó `train-final` dùng hệ số khoảng tin cậy của run backtest lgbm mới nhất đã có.
- Khi train-final chạy xong, file manifest ghi lại snapshot, ngày train cuối, commit git và run backtest đã dùng.

## 5. Đọc kết quả

**Dự báo:** file `artifacts/lgbm/<giờ>/forecast.csv` có dạng

```
ma_tinh,csyt_id,field,ds,q10,q50,q90
01,01009,tong,2026-11-25,494.88,652.37,841.51
```

Mỗi dòng là dự báo một ngày (`ds`) cho một chuỗi (`csyt_id`, chỉ tiêu `field`). Cùng thư mục có:
- `manifest.json`: train tới ngày nào, từ snapshot nào;
- `backtest_metrics.md`: điểm của model trong backtest;
- `importance.csv`: mức quan trọng của từng feature.

**Điểm backtest:** đọc `runs/<giờ>_<model>/metrics.md`. Các cột:

| Cột | Nghĩa |
|---|---|
| `wape` | sai số so với tổng số thật, càng nhỏ càng tốt |
| `bias` | dương là dự báo cao hơn thật |
| `cover80` | tỷ lệ số thật nằm trong q10–q90, mong muốn gần 0,80 |
| `mase` | so với dự báo "lặp lại tuần trước", nhỏ hơn 1 là tốt hơn |

**Dashboard:** trang demo để xem trực quan, chỉ có trên máy dev (`dashboard/` nằm trong `.gitignore`, clone về sẽ không có).

```powershell
python dashboard/build_data.py     # đọc artifact mới nhất trong artifacts/lgbm/ -> dashboard/data.js
start dashboard/index.html         # mở bằng trình duyệt; cần Internet để tải thư viện biểu đồ
```

`data.js` chứa số liệu từng CSYT nên không được commit.

## 6. Việc thường làm

**Chấm model đã train bằng số thật mới.** Vài ngày sau khi train, chạy `extract` lấy snapshot mới rồi:

```powershell
python -m forecast_v2.cli evaluate --artifact artifacts/lgbm/<giờ> --snapshot <ngày snapshot mới>
```

Kết quả ghi ra `artifacts/lgbm/<giờ>/eval_<ngày>.md`. Lưu ý: DB thường trễ khoảng 2–3 ngày, nên vài ngày cuối của snapshot có thể chưa nạp đủ và làm điểm của mấy ngày đó xấu đi.

**Cập nhật hằng tháng:** job k8s tự refit 02:00 ngày 1 hằng tháng (mục 10, Cập nhật model hằng tháng). Muốn chạy tay trên máy dev: `python -m forecast_v2.cli retrain`; máy dev không có `MODEL_STORE` nên model mới chỉ nằm trong `artifacts/lgbm/`.

**Dự báo bằng model có sẵn** (như production, không train lại):

```powershell
python -m forecast_v2.cli predict --artifact artifacts/lgbm/<giờ> --snapshot <ngày>
```

Kết quả ghi ra `runs/predict_<ngày>/forecast.csv`, cùng dạng bảng `hoc.dtm_hoc_kcb_theo_ngay_predict` (20 chỉ tiêu). Bỏ `--snapshot` thì lệnh tự đọc DB 2 năm gần nhất. Lệnh chỉ ghi DB khi biến môi trường `WRITE_DB=1`; trên máy dev đừng bật.

**Báo cáo tổng:** chạy `python -m forecast_v2.cli report`, kết quả ở `runs/<giờ>_report/report.md`. Các run được đưa vào báo cáo ghi ở mục `report` của `configs/base.yaml`; chạy lại backtest thì sửa tên run ở đó.

**Lệnh khác:** gõ `python -m forecast_v2.cli --help`, hoặc xem đầu file `src/forecast_v2/cli.py`.
- `tune`: dò tham số LightGBM bằng Optuna, chạy lâu.
- `train-far`: dự báo từ hôm nay khi dữ liệu DB dừng từ lâu.
- `weather`: tải ERA5, chỉ dùng cho báo cáo.

**Thêm ngày nghỉ mới:** sửa `calendar/vn_holidays.csv`, mỗi dòng là một khoảng ngày. Năm nào có thông báo nghỉ bù hay ngày lễ mới thì thêm dòng tương ứng. File hiện có tới hết 2027. Nếu dự báo rơi vào năm chưa có trong file, code dừng và báo `chưa có năm …` (API ngừng làm mới từ khoảng 04/12 của năm trước đó). Từ 120 ngày trước năm chưa có lịch, test `test_csv_covers_next_120_days` báo lỗi để nhắc thêm lịch.

## 7. Cấu hình

Mọi tham số nằm trong `configs/base.yaml`, có chú thích từng dòng:

| Mục | Nội dung |
|---|---|
| `clean`, `quality` | ngưỡng làm sạch và tiêu chí chọn tập chặt (đổi xong chạy lại từ bước 2) |
| `features` | `horizon` 30 ngày; `drop` là nhóm feature bỏ đi (production bỏ khí tượng: `[weather, clim]`) |
| `backtest` | ngày các gốc validation / test |
| `models` | tham số từng model (LightGBM: kết quả Optuna) |
| `fields` | 5 chỉ tiêu được dự báo |

Lịch sử mọi cấu hình đã thử và số liệu từng bước: [`docs/report_config.md`](docs/report_config.md).

## 8. Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `src/forecast_v2/` | toàn bộ code, các file chính: |
| &nbsp;&nbsp;`api.py` | API Flask và job làm mới dự báo hằng ngày |
| &nbsp;&nbsp;`production.py` | tính dự báo từ model có sẵn, chọn model đang dùng, ghi DB |
| &nbsp;&nbsp;`retrain.py` | job cập nhật model hằng tháng (refit) |
| &nbsp;&nbsp;`ai_job.py` | job AI dự báo dịch bệnh 01:00 (gọi server AI bên ngoài, không dùng LightGBM) |
| &nbsp;&nbsp;`cli.py` | điểm vào của mọi lệnh; mỗi bước một file: `extract`, `clean`, `quality`, `facilities`, `features`, `backtest`, `metrics`, `report`, `tune` |
| &nbsp;&nbsp;`models/` | LightGBM; Prophet và baseline chỉ để so sánh trong báo cáo |
| `configs/base.yaml` | toàn bộ tham số |
| `calendar/vn_holidays.csv` | lịch nghỉ lễ Việt Nam |
| `tests/` | test (`python -m pytest -q`) |
| `docs/` | `report_summary.md` (kết luận), `report_config.md` (cấu hình và số liệu), `plan_hieu_nang.md` (kế hoạch tối ưu tốc độ) |
| `dashboard/` | trang demo xem dự báo; **chỉ ở máy local, không commit** |
| `scripts/check_db.py` | so một DB với snapshot đã có (chỉ đọc) |
| `scripts/bench_api.py`, `scripts/profile_refresh.py` | đo tốc độ API và bước làm mới dự báo (`docs/plan_hieu_nang.md` mục 6) |
| `Dockerfile`, `requirements-serve.txt` | image production (mục 10) |
| `k8s/api.yaml`, `k8s/retrain.yaml` | manifest mẫu của service; CronJob cập nhật model và volume model |
| `model/` | model đóng vào image; chỉ có trên nhánh `forecast_v2` (repo này và GitLab), không lên GitHub (mục 10) |
| `data/`, `runs/`, `artifacts/` | snapshot, kết quả backtest, model; **chỉ ở máy local, không commit** (dữ liệu y tế) |

## 9. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `connection ... failed: Connection timed out` | chưa vào mạng nội bộ: bật VPN, kiểm tra bằng `Test-NetConnection` (mục 3) |
| `Thiếu DB_HOST, ...` | chưa có `.env` hoặc thiếu dòng: làm lại mục 3 |
| `No such file ... quality_report.parquet` (hoặc `features.parquet`) | snapshot chưa chạy đủ các bước trước, hoặc quên `--snapshot` nên lệnh chọn snapshot mới nhất chưa xử lý |
| Máy treo hoặc chương trình bị tắt giữa backtest / train-final | thiếu RAM: đóng bớt ứng dụng (trình duyệt, IDE), cần khoảng 8–9 GB trống |
| `calendar/vn_holidays.csv chưa có năm ...` | thêm lịch nghỉ năm đó vào file CSV (mục 6) |
| `ModuleNotFoundError: forecast_v2` | chưa bật môi trường `.venv-ml` hoặc chưa chạy `pip install -e .` |
| API trả `Đang chuẩn bị dự báo` | pod vừa khởi động: chờ vài phút. Kéo dài thì xem phần `Lỗi lần trước` trong response và log pod |
| API trả `không có lượt khám trong 28 ngày…` | CSYT ngừng gửi số, hoặc sai mã CSYT |
| API trả `Không tồn tại ma_csyt=… trong ma_tinh=…` | dùng mã tỉnh cũ: đổi sang mã sau sáp nhập 07/2025 |
| Log pod: `Gốc dự báo … cũ hơn 7 ngày` | DB đang nạp thiếu số liệu: báo bên quản lý dữ liệu |
| Pod bị `OOMKilled` | bộ nhớ dưới 2Gi (service và job cập nhật model) |
| Job cập nhật model báo lỗi | đọc dòng cuối của log; model đang dùng vẫn giữ nguyên (mục 10) |
| `GET /model` trả `canh_bao: true`, log pod có `Model không còn hơn mean4` | model đã tụt về mức Prophet cũ: train lại từ đầu trên máy dev (mục 10, Mỗi lần đưa model mới lên) |

## 10. Deploy lên k8s

### Gồm những gì

Một image (`Dockerfile`) chứa code `src/`, lịch `calendar/` và model `model/`; không có torch, prophet, xarray. Cùng image đó chạy hai việc:

| Thành phần | Chạy khi nào | Bộ nhớ |
|---|---|---|
| Deployment `python-ai-predict`: API, dự báo hằng ngày, job AI 01:00 | liên tục, 1 replica (dự báo giữ trong bộ nhớ) | request 2Gi, limit 2Gi |
| CronJob `forecast-v2-retrain`: refit model | 02:00 ngày 1 hằng tháng | request 2Gi, limit 2Gi |

Service không tự hẹn giờ: probe `/health` của k8s là thứ khởi động việc làm mới mỗi ngày và job AI.

### API

Mọi endpoint nhận và trả JSON. **Lỗi dự báo trả HTTP 200 kèm khóa `error`**, nên phải kiểm tra khóa này thay vì mã HTTP.

| Endpoint | Việc | Tham số |
|---|---|---|
| `GET /health` | trạng thái service (bảng ở mục Theo dõi) | |
| `GET /model` | model đang dùng và WAPE chấm lại mỗi lần refit (mục Cập nhật model hằng tháng) | |
| `GET /provinces` | các mã tỉnh đang bật | |
| `POST /predict/ma_csyt` | một CSYT, đủ 20 chỉ tiêu | `ma_tinh`, `ma_csyt`, `periods` (số ngày, 1–30, mặc định 30) |
| `POST /predict/daterange` | một chỉ tiêu theo ngày, kèm khoảng dao động | `province`, `column`; `ma_csyt` (theo CSYT) hoặc `data_code` (cấp tỉnh); `target_date` hoặc `start_date` + `end_date` |
| `POST /predict` | cấp tỉnh, một chỉ tiêu | `province`, `data_code`, `column`, `periods` (mặc định 6) |
| `POST /predict/datamart` | cấp tỉnh, một ngày, 18 chỉ tiêu; không ghi DB (`dry_run`) | `target_date`, `province` (bỏ trống: mọi tỉnh) |
| `POST /predict/datamart_csyt` | như `/predict/ma_csyt`, rồi ghi bảng dự báo | như `/predict/ma_csyt` |
| `POST /predict/datamart_csyt_all` | ghi bảng dự báo cho mọi CSYT ở luồng nền, trả HTTP 202 | `ma_tinh`, `ma_csyt`, `periods` (đều tùy chọn) |
| `GET` hoặc `POST /api/predict/result`, `/hoc-user/api/prediction-logs` | kết quả job AI dự báo dịch bệnh | `province`; `disease`, `date`, `ward_code` (tùy chọn) |
| `GET` hoặc `POST /predict/ai-job/trigger` | chạy job AI ngay | |
| `POST /train`, `/train/all` | không làm gì (`status: skipped`), giữ lại để nơi gọi cũ không lỗi | |

`data_code` và `column` cấp tỉnh:

| `data_code` | `column` |
|---|---|
| `DTV_DASH_NGAY_LK` | `luot_kham` |
| `DTV_DASH_NGAY_NOI_NGOAI_TRU` | `kham_benh`, `ngoai_tru`, `noi_tru` |
| `DTV_DASH_NGAY_VAO_RA` | `luot_vao`, `luot_ra` |
| `DTV_DASH_NGAY_BHYT` | `tong_hs`, `co_the`, `ko_the` |
| `DTV_DASH_NGAY_DT_TT` | `dung_tuyen`, `trai_tuyen` |
| `DTV_DASH_NGAY_CC_TV` | `cap_cuu`, `tu_vong` |
| `DTV_DASH_NGAY_TNTT` | `tong_so`, `tn_giao_thong`, `tn_lao_dong`, `tn_duoi_nuoc`, `bong`, `baoluc_xungdot`, `tu_tu`, `ngo_doc_cac_loai`, `khac`, `khong_ldo` |
| `A91` (theo tháng, tối đa 12 tháng từ tháng này) | `so_luong` |

Ví dụ (PowerShell; số liệu minh họa):

```powershell
$body = '{"province": "01", "ma_csyt": "01009", "column": "tong", "start_date": "2026-12-07", "end_date": "2026-12-07"}'
Invoke-RestMethod http://localhost:5000/predict/daterange -Method Post -ContentType application/json -Body $body
```

```json
{
  "province": "01", "ma_csyt": "01009", "column": "tong",
  "start_date": "2026-12-07", "end_date": "2026-12-07",
  "forecasts": [{"ds": "Mon, 07 Dec 2026 00:00:00 GMT", "yhat": 620.5, "yhat_lower": 480.0, "yhat_upper": 790.2}]
}
```

Lưu ý:
- Chỉ có dự báo trong cửa sổ 30 ngày sau gốc; ngày ngoài cửa sổ thì không có kết quả.
- `ma_tinh`, `province` là mã tỉnh hiện tại, tức mã sau sáp nhập 07/2025.
- Khoảng dao động cấp tỉnh là tổng `q10`/`q90` của các CSYT nên rộng hơn thực tế.
- `WRITE_DB` tắt: các endpoint ghi DB không ghi gì (`/predict/datamart_csyt` trả `inserted: 0`) và job AI không chạy.

### Theo dõi

`GET /health` trả thêm:

| Trường | Nghĩa | Nên cảnh báo khi |
|---|---|---|
| `forecast_cutoff` | gốc của dự báo đang dùng | cũ hơn 7 ngày: DB nạp thiếu hoặc job hằng ngày lỗi |
| `last_write` | lần job hằng ngày ghi DB thành công gần nhất; `null` khi pod mới lên hoặc `WRITE_DB` tắt | cũ hơn 1 ngày khi đã bật `WRITE_DB` |
| `model_train_until` | model đang dùng học tới ngày nào | cũ hơn khoảng 35 ngày: job cập nhật model không chạy hoặc lỗi |

Log có nhãn `[perf]` ghi thời gian mỗi request, mỗi bước làm mới và RAM đỉnh:

```powershell
kubectl -n dms-pm1-v20 logs deploy/python-ai-predict --since=24h | Select-String "\[perf\]"
```

### Tốc độ và tài nguyên

Đo 08/12/2026 trên máy dev: chạy image trong container giới hạn 6 GB RAM, dữ liệu lấy từ snapshot 07/12 (không đọc, không ghi DB). Thời gian request đo qua HTTP trên cùng máy. 0,5 CPU là mức `requests` trong `k8s/api.yaml`, tức mức thấp nhất khi node bận.

Thời gian tính dự báo và RAM đo lại 11/12/2026, sau khi giảm RAM cho pod giới hạn 2 GB, trong container giới hạn 2 GB. Lần làm mới gồm cả bước đọc DB: `extract.run` thật, với kết nối giả phát lại dữ liệu của snapshot 07/12 (CSV ~1,3 lần cỡ COPY thật), rồi tính dự báo và dựng dữ liệu ghi DB. Dự báo ra giống hệt bản trước khi giảm RAM.

| | 6 CPU | 0,5 CPU |
|---|---|---|
| Tính dự báo, 3.292 CSYT (không gồm đọc DB) | 41–45 s | 106 s |
| RAM đỉnh, lần làm mới đầu tiên (trước 11/12/2026: 4,5 GB) | 1,2 GB | 1,2 GB |
| RAM đỉnh sau 8 lần làm mới trong cùng process, như pod chạy 8 ngày (trước 11/12/2026: 4,9 GB sau 9 lần) | 1,7 GB | chưa đo |
| RAM giữa hai lần làm mới (dự báo giữ trong bộ nhớ) | 0,6 GB | chưa đo |
| 1 CSYT, đủ 20 chỉ tiêu (`/predict/ma_csyt`): trung vị / p95 | 14 / 16 ms | 15 / 52 ms |
| 1 tỉnh, 1 chỉ tiêu (`/predict/daterange`): trung vị / p95 | 12 / 15 ms | 13 / 54 ms |
| 1 tỉnh, đủ 23 chỉ tiêu: 23 request lần lượt | 289 ms | 478 ms |
| 16 request cùng lúc (`/predict/ma_csyt`): trung vị | 351 ms | 993 ms |
| 16 request cùng lúc: số request mỗi giây | 45 | 16 |

- **Màn hình nên đọc bảng dự báo trong DB** thay vì gọi thẳng API: pod khởi động lại thì màn hình vẫn có dự báo, và nhiều người mở cùng lúc không phải xếp hàng. Nếu gọi thẳng API thì cấp cho pod ít nhất 1–2 CPU.
- Chưa đo: pod thật, và RAM khi có cả bước đọc DB trong container. Sau khi deploy, xem log `[perf]` ở mục Theo dõi.

### Biến môi trường

| Biến | Ý nghĩa |
|---|---|
| `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD` | kết nối DB. Không có giá trị mặc định |
| `WRITE_DB` | `1` mới ghi bảng dự báo CSYT và chạy job AI; mặc định `0`. Image build từ gốc nhánh GitLab đặt sẵn `1` (từ 1.4.6) |
| `HOC_API_URL`, `PREDICT_API_URL` | job AI: API lấy ca bệnh và server AI. Image build từ gốc nhánh GitLab đã đặt sẵn |
| `PREDICT_TOKEN` | token của server AI (bí mật): đặt trong env hoặc secret của deployment |
| `SERVE_DATA_DIR` | nơi API để snapshot tạm |
| `MODEL_DIR` | không dùng: model luôn ở `model/` (image: `/app/model`). Deployment `python-ai-predict` còn `MODEL_DIR=/app/models` và volume model của prophet-api cũ: service bỏ qua, gỡ khi tiện |
| `MODEL_STORE` | volume chứa model do job cập nhật hằng tháng đưa vào (`/models`). Không đặt: chỉ dùng model trong image |

### Code nằm ở đâu

| Nơi | Nhánh | Nội dung |
|---|---|---|
| repo này (thư mục `forecast_v2/`; remote `origin` = GitHub public, lưu trữ cá nhân) | `master` | chỉ code; `model/` bị `.gitignore` |
| repo này | `forecast_v2` | `master` + thư mục `model/`; không push lên GitHub |
| GitLab `python_ai_predict` (bản clone trên máy: `D:\VNPT\python_ai_predict`) | `forecast_v2` | thư mục con `forecast_v2/` (đưa vào bằng `git subtree`, giữ lịch sử commit); ở gốc có `README.md`, `Dockerfile` build `forecast_v2/` và `k8s_service.yaml`. Code Prophet đã bỏ khỏi nhánh này; `develop` và `staging` vẫn còn tới khi merge |

Hook `.git/hooks/pre-push` của repo này chặn mọi lần push có `model/` hoặc `data/` lên GitHub. Hook chỉ nằm trên máy, không nằm trong repo: clone ở máy khác thì phải chép hook sang.

### Cập nhật model hằng tháng

Pod chỉ có 2 GB nên job không train lại từ đầu (cần ~8 GB) mà **refit**: giữ nguyên cây của model đang dùng, chỉnh giá trị lá theo 30 ngày số mới nhất (lá = 0,9 × cũ + 0,1 × mới). Tập CSYT, config và hệ số khoảng tin cậy giữ nguyên. Vì sao refit mà không train tiếp, và giới hạn của refit: `docs/cap_nhat_model_hang_thang.md`.

CronJob `forecast-v2-retrain` (`k8s/retrain.yaml`) chạy 02:00 ngày 1 hằng tháng, cùng image với service, chỉ đọc DB:
1. Đọc DB 2 năm như API; gốc là ngày cuối có số đủ.
2. Chấm lại tháng vừa qua, từ ngày model đang dùng học tới (tối đa 30 ngày): WAPE của model đang dùng, model trong image (train lại từ đầu, chưa refit) và mean4, trên cùng các ngày.
3. Refit bằng 30 ngày mới nhất, dự báo thử, chép vào volume `forecast-v2-models` kèm lịch sử chấm.
4. API tự dùng model mới từ lần làm mới kế tiếp (00:00 hôm sau). Giữa image và volume, bản nào có `train_until` mới hơn thì được dùng.

Job báo lỗi và **giữ nguyên model đang dùng** khi: chưa đủ 14 ngày số mới, dưới 80% CSYT tập chặt có số (DB nạp thiếu), hoặc dự báo thử bị thiếu.

**Theo dõi:** `GET /model` trả `model_train_until`, `train_lai_tu_dau` (ngày model gốc được train từ đầu), `canh_bao` của lần chấm mới nhất, và `lich_su` mỗi lần chấm:

| Trường | Nghĩa |
|---|---|
| `cham_tu`, `cham_den`, `diem` | các ngày được chấm, số điểm (CSYT × chỉ tiêu × ngày) |
| `wape_model` | sai số của model đang dùng trên các ngày đó; thấp là tốt |
| `wape_model_image` | cùng các ngày, model trong image (train lại từ đầu, không refit); `null` khi image khác config. Cao hơn `wape_model` nghĩa là refit đang giúp |
| `wape_mean4` | cùng các ngày, trung bình 4 tuần cùng thứ |
| `canh_bao` | `wape_model ≥ wape_mean4`: model đã tụt về mức Prophet cũ (ở 8 gốc backtest, Prophet cũ chưa lần nào hơn mean4 quá 1%). Nên train lại từ đầu theo mục dưới |

WAPE từng tháng dao động mạnh theo dữ liệu (Tết, DB nạp thiếu: 0,20–0,49 trong năm 2026), nên so các cột trong cùng một dòng, không so với một con số cố định. Model vừa train từ đầu cũng có tháng chỉ hơn mean4 2–3%: một tháng `canh_bao` có thể chỉ là tháng khó, hai tháng liền thì nên train lại. Log job và log pod API cũng ghi dòng cảnh báo.

Cài đặt một lần (người quản lý cụm):

```powershell
# Sửa image trong file thành image service đang chạy; secret forecast-v2-db: xem đầu k8s/api.yaml
kubectl apply -f k8s/retrain.yaml
# Cho service đọc volume
kubectl -n dms-pm1-v20 set volume deployment/python-ai-predict --add --name=models --type=pvc --claim-name=forecast-v2-models --mount-path=/models --read-only
kubectl -n dms-pm1-v20 set env deployment/python-ai-predict MODEL_STORE=/models
# Chạy thử ngay, không chờ ngày 1, và xem log
kubectl -n dms-pm1-v20 create job retrain-thu --from=cronjob/forecast-v2-retrain
kubectl -n dms-pm1-v20 logs -f job/retrain-thu
```

- **Mỗi lần deploy image mới** phải đổi cả image của CronJob: `kubectl -n dms-pm1-v20 set image cronjob/forecast-v2-retrain retrain=<image>` (nên thêm vào Jenkins). Nếu quên mà code mới đã đổi feature, model train bằng code cũ sẽ làm lượt dự báo lỗi.
- **Quay lại model trước:** xóa thư mục mới nhất trong volume; lần làm mới kế tiếp API dùng bản trước đó.
- **Đổi config, feature, tune lại, hoặc `canh_bao`:** train lại từ đầu theo mục dưới. Tháng sau job refit model vừa đưa lên; lịch sử chấm bắt đầu lại.

### Mỗi lần đưa model mới lên

Cần khi đổi config, feature, tham số, hoặc khi `GET /model` cảnh báo. Cập nhật số liệu hằng tháng đã có job refit ở trên.

```powershell
# 1. Train lại trên laptop (mục 4): extract → quality → facilities → features → backtest → calibrate → train-final
#    -> artifacts/lgbm/<giờ>/ (có static.csv). Kiểm tra số liệu trước khi đưa lên.
# 2. Nhánh forecast_v2 của repo này: code mới nhất + model mới
git checkout forecast_v2
git merge master
$a = "artifacts/lgbm/<giờ>"
Copy-Item "$a/lgbm_q10.txt","$a/lgbm_q50.txt","$a/lgbm_q90.txt","$a/config.yaml","$a/manifest.json","$a/static.csv","$a/interval_factors_lgbm.csv" model/ -Force
git add -f model
git commit -m "model: artifacts/lgbm/<giờ>"
git checkout master
# 3. Đưa lên GitLab: kéo nhánh forecast_v2 của repo này vào thư mục con forecast_v2/ của bản clone GitLab
cd D:\VNPT\python_ai_predict
git checkout forecast_v2
git pull
git subtree pull --prefix=forecast_v2 D:/VNPT/python_ai_predict-develop/forecast_v2 forecast_v2 -m "forecast_v2: model <giờ>"
git push origin forecast_v2
# 4. Deploy: merge nhánh forecast_v2 vào staging (merge request trên GitLab). Jenkins build Dockerfile ở gốc
#    và thay image của deployment python-ai-predict.
```

`k8s/api.yaml` chỉ dùng khi muốn chạy thành một deployment riêng thay vì thay image của `python-ai-predict`.

Thử image trên máy trước khi push (trong thư mục này hoặc ở gốc bản clone GitLab):

```powershell
docker build -t forecast-v2:test .
# -e WRITE_DB=0: image build ở gốc bản clone GitLab bật sẵn ghi DB
docker run --rm --env-file .env -e WRITE_DB=0 -p 5000:5000 forecast-v2:test
# terminal khác: vài phút sau khi khởi động
curl.exe -X POST http://localhost:5000/predict/ma_csyt -H "Content-Type: application/json" -d '{\"ma_tinh\": \"01\", \"ma_csyt\": \"01009\", \"periods\": 7}'
```

### Trước khi merge vào staging

Jenkins chỉ thay image, không đổi cấu hình của deployment `python-ai-predict`, nên người quản lý cụm cần kiểm tra (`kubectl -n dms-pm1-v20 get deploy python-ai-predict -o yaml`):
1. Có đủ biến `DB_*`, trỏ vào DB prod. Service không có giá trị mặc định. Số thật trên DB dev/test dừng ở 18/06/2026 (kiểm tra 07/12/2026): nối vào đó thì service chạy được nhưng chỉ ra dự báo 08/06–07/07/2026.
2. Có `PREDICT_TOKEN` (job AI), cách đặt ở mục Bật ghi DB.
3. Bộ nhớ: limit 2Gi (mức tối đa của cụm). Mỗi ngày đỉnh khoảng 1,7 GB (giả lập 8 ngày trong container 2 GB, 11/12/2026): còn dư ~0,3 GB nên không đặt thấp hơn.
4. Image build từ gốc nhánh GitLab bật sẵn `WRITE_DB=1` (từ 1.4.6): pod lên là ghi bảng dự báo CSYT và chạy job AI, nên trước khi thay image phải chắc không còn service Prophet nào ghi cùng bảng. Deployment đặt `WRITE_DB=0` thì env đó thắng image, bảng dự báo CSYT và log job AI ngừng cập nhật.
5. Có `readinessProbe` hoặc `livenessProbe` gọi `GET /health` (mẫu trong `k8s/api.yaml`), đặt `timeoutSeconds: 10` vì mặc định 1 giây là quá ngắn khi pod bận. Không ai gọi `/health` hay API thì không có dự báo mới và không ghi DB.

### Bật ghi DB

Image build từ gốc nhánh GitLab đặt sẵn `WRITE_DB=1` (từ 1.4.6); `forecast_v2/Dockerfile` (build trên máy dev) vẫn để `0`. Env của deployment thắng image:

```powershell
# Token của server AI (lần đầu): để trong secret, không viết vào manifest hay code
kubectl -n dms-pm1-v20 create secret generic python-ai-predict-ai --from-literal=PREDICT_TOKEN=<token>
kubectl -n dms-pm1-v20 set env deployment/python-ai-predict --from=secret/python-ai-predict-ai
# Tắt ghi DB: WRITE_DB=0; bật lại: WRITE_DB=1
kubectl -n dms-pm1-v20 set env deployment/python-ai-predict WRITE_DB=1
```

Mỗi lệnh `set env` khởi động lại pod: vài phút đầu API trả `Đang chuẩn bị dự báo`. Env của deployment giữ nguyên qua các lần Jenkins thay image.

Khi bật `"1"`:
- mỗi ngày, sau khi làm mới dự báo, service xóa rồi chèn 30 ngày dự báo của mọi CSYT vào `hoc.dtm_hoc_kcb_theo_ngay_predict` theo `(ma_tinh, csyt_id, time_id)`;
- `/predict/datamart_csyt`, `/predict/datamart_csyt_all` ghi được;
- job AI 01:00 chạy và upsert `hoc.ai_prediction_logs`.

Các lần ghi bảng dự báo tự xếp hàng bằng khóa `pg_advisory_xact_lock` nên không tạo dòng trùng. Nếu service Prophet vẫn chạy ở deployment khác thì phải tắt job ghi của nó trước, vì nó không dùng khóa này.
