# forecast_v2: dự báo lượt khám 30 ngày cho cơ sở y tế

Dự án lấy số lượt khám chữa bệnh hằng ngày của từng cơ sở y tế (CSYT) từ database (chỉ đọc). Dữ liệu được làm sạch và ghép với lịch nghỉ lễ Việt Nam, kể cả Tết và âm lịch. Sau đó dự án train model **LightGBM** để dự báo 30 ngày tới cho 5 chỉ tiêu: `tong`, `luot_kham`, `ngoai_tru`, `noi_tru`, `cap_cuu`.

Mỗi dự báo gồm 3 con số:
- `q50`: con số dự báo chính;
- `q10` và `q90`: cận dưới và cận trên, khoảng giữa hai cận chứa số thật khoảng 80% số lần.

Model này thay cho Prophet của hệ thống cũ. Kết quả trên tập test (WAPE, sai số tuyệt đối chia cho tổng số thật, càng nhỏ càng tốt):

| Model | WAPE test |
|---|---|
| LightGBM | 0,262 |
| Prophet đang chạy | 0,425 |

Chi tiết: [`docs/report_summary.md`](docs/report_summary.md).

> Dự án chỉ **đọc** database: mọi kết nối mở ở chế độ READ ONLY. Code không ghi, sửa hay xóa gì trong DB.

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
- Bước cài mất vài phút vì `requirements-ml.txt` có cả `torch`, `neuralforecast` và `prophet`. Các gói này chỉ dùng cho các model so sánh trong báo cáo, nhưng test và backtest cần chúng.

Kiểm tra cài đặt bằng cách chạy test. Lệnh này không cần DB, test kết nối DB sẽ tự bỏ qua nếu không vào được.

```powershell
python -m pytest -q                        # ~4 phút; kết quả đúng: "55 passed" (hoặc vài "skipped" nếu không vào được DB)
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
- Bước 5 có thể thêm `prophet_prod` (Prophet như hệ thống cũ) và `prophet_clean` vào `--models` để so sánh, mất thêm khoảng 10 phút.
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

**Dashboard:** dashboard dùng để xem trực quan, chỉ chạy trên máy của bạn.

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

**Train lại định kỳ** (ví dụ hằng tháng): chạy lại các bước 1–4 và 7 ở mục 4 trên snapshot mới. Xem `forecast.csv` hoặc dashboard, thấy hợp lý mới đưa model lên production.

**Báo cáo tổng:** chạy `python -m forecast_v2.cli report`, kết quả ở `runs/<giờ>_report/report.md`. Các run được đưa vào báo cáo ghi ở mục `report` của `configs/base.yaml`; chạy lại backtest thì sửa tên run ở đó.

**Lệnh khác:** gõ `python -m forecast_v2.cli --help`, hoặc xem đầu file `src/forecast_v2/cli.py`.
- `tune`: dò tham số LightGBM bằng Optuna, chạy lâu.
- `train-far`: dự báo từ hôm nay khi dữ liệu DB dừng từ lâu.
- `weather`: tải ERA5, chỉ dùng cho báo cáo.

**Thêm ngày nghỉ mới:** sửa `calendar/vn_holidays.csv`, mỗi dòng là một khoảng ngày. Năm nào có thông báo nghỉ bù hay ngày lễ mới thì thêm dòng tương ứng. File hiện có tới hết 2027. Nếu dự báo rơi vào năm chưa có trong file, code dừng và báo `chưa có năm …`.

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
| `src/forecast_v2/` | code: `cli.py` là điểm vào; mỗi bước một file (`extract`, `quality`, `facilities`, `features`, `backtest`, `metrics`, `report`…); `models/` chứa LightGBM, Prophet, TiDE, baseline |
| `configs/base.yaml` | toàn bộ tham số |
| `calendar/vn_holidays.csv` | lịch nghỉ lễ Việt Nam |
| `tests/` | test (`python -m pytest -q`) |
| `docs/` | `report_summary.md` (kết luận), `report_config.md` (cấu hình và số liệu) |
| `dashboard/` | trang xem dự báo |
| `scripts/check_db.py` | so một DB với snapshot đã có (chỉ đọc) |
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
