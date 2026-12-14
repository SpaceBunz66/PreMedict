# Cập nhật model hằng tháng trong giới hạn 2 GB: refit, train tiếp hay giữ nguyên

Thử nghiệm ngày 11/12/2026. **Người dùng chốt 14/12/2026:** job hằng tháng refit (mục 4); đã làm và đo trong container 2 GB (mục 5). Script, log, kết quả và model gốc của thử nghiệm: `runs/20261211_cap-nhat-hang-thang/` (chỉ có trên máy dev, không commit).

## 1. Vấn đề

- Cụm chỉ cho pod tối đa **2 GB RAM**. Job train lại trước 14/12/2026 (`retrain.py`, `k8s/retrain.yaml` limit 12Gi) train lại từ đầu trên toàn bộ dữ liệu từ 2021. Lần đo bước train-final ngày 26/11 cho đỉnh 8,35 GB, nên job này **không chạy được trên cụm**. Job cũng chưa từng chạy trọn lần nào, kể cả trên máy dev.
- Train lại từ đầu dưới 2 GB thì riêng ma trận mẫu đã là 8,9 triệu × 59 cột × 4 byte = 2,1 GB. Muốn làm được phải dựng mẫu theo lô CSYT, ghi ra đĩa rồi cho LightGBM đọc dần (`lgb.Sequence`). Ước tính 2–3 ngày làm, chạy chậm (khoảng 45–60 phút mỗi lần train trên 2 CPU) và chưa đo. **Người dùng chốt bỏ cách này.**
- Hướng thay thế: cập nhật model đang dùng chỉ bằng khoảng 30 ngày dữ liệu mới, theo một trong hai cách:
  - **refit** (`Booster.refit`): giữ cấu trúc cây, giá trị lá = d × cũ + (1 − d) × mới;
  - **train tiếp** (`lgb.train(..., init_model=…)`): thêm cây học trên dữ liệu mới.

## 2. RAM: cả hai cách đều chạy được trong 2 GB

Đo trong container Linux giới hạn 2 GB, dùng image 1.4.8, snapshot 01/12 và model production, với 332 nghìn mẫu của 30 ngày mới (`finetune_ram.py`):

| Bước | Refit | Train tiếp (+50 cây) |
|---|---|---|
| Đọc 2 năm dữ liệu (mọi CSYT) | 1,02 GB | 1,03 GB |
| Dựng feature cho 336 CSYT tập chặt | 1,10 GB | 1,12 GB |
| Cập nhật 3 model q50, q10, q90 | **1,53 GB** (1,71 GB nếu không `malloc_trim`) | **1,12 GB** |
| Thời gian (2 CPU) | 38 s | 55 s |

- RAM không tăng theo tháng: cửa sổ đọc luôn là 2 năm, mẫu luôn là 1 tháng.
- Phải chạy bằng CronJob riêng. Không chạy trong pod API, vì pod này đã giữ khoảng 0,6 GB dự báo và lúc làm mới hằng ngày đỉnh lên 1,7 GB.
- Chưa đo trọn job thật (đọc DB, thi thử, dự báo thử). Các bước này chạy lần lượt, nên mình dự đoán vẫn dưới 2 GB.
- Dễ sai khi làm thật: các cột category phải được xếp theo đúng danh mục lúc train (`booster.pandas_categorical`). Nếu không, cây cũ đọc sai mã mà không báo lỗi gì.

## 3. Độ chính xác: không cách nào hơn việc giữ nguyên model

Cách làm thử nghiệm (`finetune_eval.py`, snapshot 25/11, cùng config với model production):
1. Train một model gốc từ đầu tới 01/01/2026.
2. Cứ mỗi 30 ngày cập nhật nối tiếp, mỗi lần chỉ bằng 30 ngày mới, giống job thật. Làm 10 lần.
3. Sau mỗi lần cập nhật, chấm WAPE q50 trên 30 ngày tiếp theo.

Mốc so sánh "train lại từ đầu" lấy từ backtest `20261127-110228` (chỉ có 4 gốc). Model gốc cho WAPE 0,2685 ở gốc 01/01, đúng bằng backtest, nên cách dựng thử nghiệm khớp với pipeline thật.

| Gốc | Không cập nhật | Refit 0,9 | Refit 0,7 | Train tiếp +20 | Train tiếp +50 | Train lại từ đầu |
|---|---|---|---|---|---|---|
| 31/01 (có Tết) | 0,387 | 0,380 | **0,373** | 0,384 | 0,506 | 0,381 |
| 02/03 | 0,248 | 0,251 | 0,266 | 0,311 | 0,340 | **0,237** |
| 01/04 | 0,226 | 0,230 | 0,245 | 0,273 | 0,287 | **0,222** |
| 01/05 | 0,238 | 0,242 | 0,247 | 0,374 | 0,499 | **0,235** |
| 31/05 | **0,205** | 0,215 | 0,221 | 0,242 | 0,644 | |
| 30/06 | **0,208** | 0,211 | 0,214 | 0,241 | 1,211 | |
| 30/07 | 0,363 | 0,369 | **0,346** | 0,807 | 3,737 | |
| 29/08 | **0,487** | 0,499 | 0,510 | 0,579 | 1,057 | |
| 28/09 | **0,297** | 0,329 | 0,371 | 0,302 | 0,378 | |
| 28/10 | 0,252 | **0,251** | 0,263 | 0,339 | 0,396 | |
| **Trung bình 10 gốc** | **0,291** | 0,298 (+2,3%) | 0,306 (+5%) | 0,385 (+32%) | 0,906 | |
| **Trung bình 4 gốc đầu** | 0,274 | 0,276 | 0,283 | 0,335 | 0,408 | **0,269** |

Gốc 30/06 và 28/09 có ít điểm chấm (lần lượt khoảng 11 nghìn và 8 nghìn, các gốc khác 19–24 nghìn), vì nhiều ngày sau hai gốc đó bị đánh dấu thiếu số (`available_mask = 0`). Với gốc 28/09, giai đoạn này trùng lần DB nạp thiếu 28/09–16/10 đã biết. Nguyên nhân ở gốc 30/06 chưa xem.

- **Train tiếp: loại.** Mỗi tháng nó thêm cây học theo riêng tháng đó, sai lệch cộng dồn: với +50 cây/tháng, WAPE lên tới 3,7.
- **Refit 0,9 là cách tốt nhất trong hai cách**, nhưng **trung bình kém việc giữ nguyên model 2,3%** và chỉ thắng 2/10 tháng.
  - Giả thuyết, chưa kiểm tra: khi refit, LightGBM kéo về 0 những lá không có mẫu trong tháng mới (ví dụ lá cho Tết, ngày lễ), mỗi tháng thêm 10%. Một tháng dữ liệu không phủ hết các kiểu ngày.
- Chỉ **train lại từ đầu** tốt hơn giữ nguyên model, khoảng 2% trên 4 gốc. Nhưng cách này cần khoảng 8 GB.

## 4. Quyết định 14/12/2026

Hai lựa chọn khi đó: (1) job refit 0,9; (2) bỏ job, train lại từ đầu thủ công. Người dùng chọn **refit** và tự theo dõi: điểm tụt nhiều sau vài tháng thì train lại từ đầu trên máy dev rồi đưa model lên. Cách làm (`retrain.py`, README mục 10):

- **Không thi thử.** Với ngưỡng 2%, bước thi thử 14 ngày sẽ từ chối khoảng nửa số tháng, vì refit thường kém giữ nguyên 1–3%. Trong khi đó chuỗi refit 10 tháng không thi thử vẫn ổn định (mục 3).
- **Chấm lại tháng vừa qua** trước khi refit: WAPE của model đang dùng, model trong image (train lại từ đầu, không refit) và mean4, trên cùng các ngày. Kết quả ghi vào `lich_su` trong `manifest.json`; API trả ở `GET /model`, có `canh_bao`.
- **Mức cảnh báo "không hơn Prophet cũ"** dùng mean4 trên cùng các ngày làm mốc, vì hai lý do:
  - Image không có Prophet, và WAPE của chính Prophet dao động 0,34–0,68 theo tháng, nên không thể so với một con số cố định.
  - Ở 8 gốc backtest, Prophet cũ chưa lần nào hơn mean4 quá 1%. Vì vậy `wape_model ≥ wape_mean4` nghĩa là model đã tụt về mức Prophet cũ.

  Model vừa train từ đầu cũng có 2/8 gốc chỉ hơn mean4 2–3%, nên một tháng cảnh báo có thể chỉ là tháng khó.
- **Refit đúng 30 ngày mới nhất.** RAM tỉ lệ với số mẫu: 60 ngày sẽ vượt 2 GB.

## 5. RAM đo trong container 2 GB (14/12/2026)

Image build từ Dockerfile gốc bản clone GitLab với code này; `--memory=2g --memory-swap=2g --cpus=2`; snapshot 01/12. Model gốc là model thử nghiệm train tới 01/01/2026, nên mỗi lần có đủ 30 ngày mới.

| Lượt đo | RAM đỉnh process | Đỉnh cgroup (k8s tính) |
|---|---|---|
| Job, lần đầu: trước khi trả bộ nhớ trước dự báo thử và trước khi cho Arrow dùng malloc hệ thống | 1,73–1,79 GB | 1,80–1,86 GB |
| Job, 4 lần nối tiếp (mỗi lần một container, refit từ model của lần trước) | 1,19–1,26 GB, không tăng qua các lần | 1,19–1,37 GB |
| Job đầy đủ, kể cả `extract` (kết nối DB giả phát lại snapshot) | 1,35 GB | 1,52 GB |
| API, 5 lần làm mới trong cùng process (kể cả `extract` giả), model trong image | 1,31 → 1,55 → 1,73 GB, rồi đứng ở 1,73 GB; giữ giữa hai lần 0,54–0,63 GB | 1,79 GB |

- Đỉnh của job nằm ở bước dự báo thử: bước này tốn như một lần làm mới của API.
- API khớp với lần đo ngày 11/12 (1,7 GB sau 8 lần), tức thay đổi lần này không làm API tốn thêm. Chỗ dư của API chỉ khoảng 0,25 GB và chưa tính job AI lúc 01:00; job refit chạy ở pod riêng nên không cộng vào.
- Sau bước refit, job gọi `release_memory()`, và `cli.py` đặt `ARROW_DEFAULT_MEMORY_POOL=system` như `api.py`. Nhờ vậy đỉnh giảm khoảng 0,5 GB.
- Refit giữ đúng 200 cây mỗi model, nên file model và RAM không lớn dần theo tháng. `lich_su` chỉ thêm một dòng mỗi tháng.
- Trong chuỗi 4 lần, WAPE chấm lại giảm dần (0,2522 → 0,2497 → 0,2478 → 0,2460). Đây là cùng 30 ngày được refit nhiều lần, nên chỉ chứng tỏ cơ chế chạy đúng, không phải số đo độ chính xác.
- Job đầy đủ chấm ra 0,2522, đúng bằng số của thử nghiệm ở gốc 28/10: cách chấm của job khớp với thử nghiệm.

## 6. Chưa kiểm chứng

- Mức cảnh báo theo mean4 mới dựa trên 8 gốc backtest.
- RAM với DB thật trên pod: bước `extract` mới đo bằng kết nối giả. Lần chạy đầu trên cụm, xem dòng `RAM đỉnh` trong log job.
