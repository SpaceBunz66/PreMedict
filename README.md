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

**Train lại định kỳ** (ví dụ hằng tháng): chạy lại các bước 1–4 và 7 ở mục 4 trên snapshot mới. Xem `forecast.csv` hoặc dashboard, thấy hợp lý mới đưa model lên production (mục 10).

**Dự báo bằng model có sẵn** (như production, không train lại):

```powershell
python -m forecast_v2.cli predict --artifact artifacts/lgbm/<giờ> --snapshot <ngày>
```

Kết quả ghi ra `runs/predict_<ngày>/forecast.csv`, cùng dạng bảng dự báo của hệ thống cũ (20 chỉ tiêu). Bỏ `--snapshot` thì lệnh tự đọc DB 2 năm gần nhất. Lệnh chỉ ghi DB khi biến môi trường `WRITE_DB=1`; trên máy dev đừng bật.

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
| `docs/` | `report_summary.md` (kết luận), `report_config.md` (cấu hình và số liệu), `plan_hieu_nang.md` (kế hoạch tối ưu tốc độ) |
| `dashboard/` | trang demo xem dự báo; **chỉ ở máy local, không commit** |
| `scripts/check_db.py` | so một DB với snapshot đã có (chỉ đọc) |
| `scripts/bench_api.py`, `scripts/profile_refresh.py` | đo tốc độ API và bước làm mới dự báo (`docs/plan_hieu_nang.md` mục 6) |
| `Dockerfile`, `requirements-serve.txt`, `k8s/` | image production và manifest k8s (mục 10) |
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

## 10. Deploy lên k8s

### Gồm những gì

Một image (`Dockerfile`) chứa code `src/`, lịch `calendar/` và model `model/`; không có torch, prophet, xarray. Trên nhánh GitLab `forecast_v2`, service này **thay hẳn** `prophet-api` cũ: `Dockerfile` ở gốc nhánh build image này, nên Jenkins (`docker build .` ở gốc repo, rồi `kubectl set image deployment/python-ai-predict`) đưa nó vào đúng deployment cũ, giữ cổng NodePort 30078.

| Việc | Cách làm |
|---|---|
| Dự báo theo CSYT (30 ngày, 20 chỉ tiêu) | LightGBM cho các CSYT trong `model/static.csv` (2.791); CSYT khác còn lượt khám trong 28 ngày tới gốc (khoảng 440 CSYT nhỏ, 11% lượt) dùng mean4 = trung bình 4 ngày cùng thứ |
| Cấp tỉnh (`data_code` `DTV_DASH_NGAY_*`) | tổng dự báo các CSYT trong tỉnh: SQL dashboard cấp tỉnh của code cũ cũng là tổng theo CSYT của cùng bảng |
| A91 (sốt xuất huyết, theo tháng) | trung bình cùng tháng của 3 năm trước. Code cũ luôn ra 0 vì SQL lấy tháng 2023–2024 nhưng lọc số năm 2025 |
| Job AI 01:00 hằng ngày | chép từ `daily_ai_predict_job.py`: gửi ca bệnh mỗi tỉnh sang server AI dự báo dịch, lưu `hoc.ai_prediction_logs` |
| Ghi bảng `hoc.dtm_hoc_kcb_theo_ngay_predict` | mỗi ngày sau khi làm mới dự báo (thay job 2 ngày/lần của code cũ), chỉ khi `WRITE_DB=1` |

- **Model:** LightGBM train trên tập chặt, dự báo mọi CSYT còn hoạt động có ít nhất một chỉ tiêu đủ lớn. CSYT mới lên hệ thống sau lần train cuối dùng mean4 tới lần train sau.
- **Chỉ tiêu:** model dự báo trực tiếp 5 chỉ tiêu (`tong`, `luot_kham`, `ngoai_tru`, `noi_tru`, `cap_cuu`). 15 chỉ tiêu còn lại (BHYT, vào/ra viện, tai nạn…) bằng dự báo `tong` nhân tỉ lệ chỉ tiêu/`tong` của 28 ngày gần nhất.
- **Ngày bắt đầu dự báo:** sau ngày cuối có dữ liệu đã nạp đủ. DB trễ khoảng 2 ngày, nên các ngày còn đang nạp (dưới 85% số CSYT đã báo cáo) không được dùng làm gốc dự báo. Khi DB nạp thiếu kéo dài (như 28/09–16/10/2026), gốc đứng yên và log có cảnh báo `Gốc dự báo … cũ hơn 7 ngày`; xem `last_data_date` trong response.
- **Lỗi khi làm mới dự báo:** API vẫn trả bản dự báo cũ và 30 phút sau mới đọc DB lại.

### API: giống và khác code cũ

Mọi endpoint của `prophet-api` cũ giữ nguyên request, các key của response và kiểu báo lỗi (HTTP 200 kèm `error`): `GET /health`, `/provinces`; `POST /predict`, `/predict/daterange`, `/predict/datamart`, `/predict/ma_csyt`, `/predict/datamart_csyt`, `/predict/datamart_csyt_all`, `/predict/ai-job/trigger`, `/api/predict/result`, `/hoc-user/api/prediction-logs`, `/train`, `/train/all`. Khác:
- Dự báo tính sẵn một lần mỗi ngày, không train theo từng request. Sau khi pod khởi động, vài phút đầu API trả lỗi `Đang chuẩn bị dự báo`.
- `periods` tối đa 30 ngày (A91: 12 tháng từ tháng này). `/predict/daterange` chỉ trả được ngày nằm trong cửa sổ đang dự báo.
- `ma_tinh`, `province` là mã tỉnh hiện tại, tức mã sau sáp nhập 07/2025.
- Khoảng tin cậy cấp tỉnh là tổng `q10`/`q90` của các CSYT nên rộng hơn thực tế.
- `/predict/datamart` không ghi gì (luôn `dry_run`): code cũ ghi dòng dự báo vào chính bảng số thật `hoc.dtm_hoc_kcb_theo_ngay`.
- `/train`, `/train/all` trả `status: skipped`: model train trên máy dev (mục 4) rồi đóng vào image.
- `WRITE_DB` tắt: endpoint ghi DB trả `inserted: 0` và job AI không chạy.

### Biến môi trường

| Biến | Ý nghĩa |
|---|---|
| `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD` | DB, cùng tên với code cũ. Không có giá trị mặc định |
| `WRITE_DB` | `1` mới ghi bảng dự báo CSYT và chạy job AI; mặc định `0` |
| `HOC_API_URL`, `PREDICT_API_URL` | job AI: API lấy ca bệnh và server AI. Image build từ gốc nhánh GitLab đặt sẵn như code cũ |
| `PREDICT_TOKEN` | token của server AI (bí mật): đặt trong env hoặc secret của deployment |
| `MODEL_DIR`, `SERVE_DATA_DIR` | thư mục model (image: `/app/model`) và nơi API để snapshot tạm |

### Code nằm ở đâu

| Nơi | Nhánh | Nội dung |
|---|---|---|
| repo này (thư mục `forecast_v2/`; remote `origin` = GitHub public, lưu trữ cá nhân) | `master` | chỉ code; `model/` bị `.gitignore` |
| repo này | `forecast_v2` | `master` + thư mục `model/`; không push lên GitHub |
| GitLab `python_ai_predict` (bản clone trên máy: `D:\VNPT\python_ai_predict`) | `forecast_v2` | tách từ `develop`: thư mục con `forecast_v2/` (đưa vào bằng `git subtree`, giữ lịch sử commit); ở gốc chỉ còn `Dockerfile` build `forecast_v2/` và `k8s_service.yaml`, code `prophet-api` cũ đã bỏ khỏi nhánh này (`develop`, `staging` vẫn giữ) |

Hook `.git/hooks/pre-push` của repo này chặn mọi lần push có `model/` hoặc `data/` lên GitHub. Hook chỉ nằm trên máy, không nằm trong repo: clone ở máy khác thì phải chép hook sang.

### Mỗi lần đưa model mới lên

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
docker run --rm --env-file .env -p 5000:5000 forecast-v2:test
# terminal khác: vài phút sau khi khởi động
curl.exe -X POST http://localhost:5000/predict/ma_csyt -H "Content-Type: application/json" -d '{\"ma_tinh\": \"01\", \"ma_csyt\": \"01009\", \"periods\": 7}'
```

### Trước khi merge vào staging

Jenkins chỉ thay image, không đổi cấu hình của deployment `python-ai-predict`, nên người quản lý cụm cần kiểm tra (`kubectl -n dms-pm1-v20 get deploy python-ai-predict -o yaml`):
1. Có đủ biến `DB_*`. Code cũ có giá trị mặc định trong `read_pg.py` (DB dev/test), code mới thì không. Số thật trên DB dev/test dừng ở 18/06/2026 (kiểm tra 07/12/2026): nối vào đó thì service chạy được nhưng chỉ ra dự báo 08/06–07/07/2026.
2. Có `PREDICT_TOKEN` (job AI), cách đặt ở mục Bật ghi DB.
3. Bộ nhớ: request 4Gi, limit 6Gi. Dự báo mỗi ngày đỉnh khoảng 4,2 GB; limit của Prophet cũ có thể thấp hơn.
4. Image để `WRITE_DB=0`. Khi đã được duyệt ghi DB thì bật bằng env của deployment (mục Bật ghi DB), không sửa `Dockerfile`. Chưa bật thì sau khi thay service, bảng dự báo CSYT và log job AI ngừng cập nhật.
5. Có `readinessProbe` hoặc `livenessProbe` gọi `GET /health` (mẫu trong `k8s/api.yaml`). Service không tự hẹn giờ như code cũ: không ai gọi `/health` hay API thì không có dự báo mới và không ghi DB.

### Bật ghi DB

`WRITE_DB` trong image luôn là `"0"`. Bật bằng env của deployment, không sửa `Dockerfile`:

```powershell
# Token của server AI (lần đầu): để trong secret, không viết vào manifest hay code
kubectl -n dms-pm1-v20 create secret generic python-ai-predict-ai --from-literal=PREDICT_TOKEN=<token>
kubectl -n dms-pm1-v20 set env deployment/python-ai-predict --from=secret/python-ai-predict-ai
# Bật ghi DB; tắt lại: WRITE_DB=0
kubectl -n dms-pm1-v20 set env deployment/python-ai-predict WRITE_DB=1
```

Mỗi lệnh `set env` khởi động lại pod: vài phút đầu API trả `Đang chuẩn bị dự báo`. Env của deployment giữ nguyên qua các lần Jenkins thay image.

Khi bật `"1"`:
- mỗi ngày, sau khi làm mới dự báo, service xóa rồi chèn 30 ngày dự báo của mọi CSYT vào `hoc.dtm_hoc_kcb_theo_ngay_predict` theo `(ma_tinh, csyt_id, time_id)`, giống code cũ;
- `/predict/datamart_csyt`, `/predict/datamart_csyt_all` ghi như code cũ;
- job AI 01:00 chạy và upsert `hoc.ai_prediction_logs`.

Các lần ghi bảng dự báo tự xếp hàng bằng khóa `pg_advisory_xact_lock` nên không tạo dòng trùng. Nếu `prophet-api` cũ vẫn chạy ở deployment khác thì phải tắt job ghi của nó trước, vì khóa này không áp dụng cho code cũ.
