# Image production forecast_v2 (plan §8): API thay prophet-api cũ, tự làm mới dự báo, ghi DB và chạy job AI mỗi ngày.
# Model đóng sẵn trong model/ (copy từ artifacts/lgbm/<run> sau mỗi lần train-final, xem README mục 10).
# Nhánh GitLab forecast_v2 có bản ở gốc repo (Dockerfile gốc, đường dẫn forecast_v2/...): sửa ở đây thì sửa cả bản đó.
FROM python:3.11-slim

# LightGBM cần OpenMP (libgomp1); tzdata để TZ=Asia/Ho_Chi_Minh có hiệu lực (ngày của snapshot, lịch dự báo)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 tzdata && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 2000 appuser

WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# Chạy từ mã nguồn (PYTHONPATH), không pip install: code tìm calendar/, data/, runs/ theo thư mục gốc /app
COPY calendar/ calendar/
COPY src/ src/
COPY model/ model/
RUN mkdir -p data runs && chown -R appuser:appuser /app

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/model \
    TZ=Asia/Ho_Chi_Minh \
    WRITE_DB=0

USER appuser
EXPOSE 5000
# 1 worker: dự báo giữ trong bộ nhớ của process; timeout dài cho request đầu trong lúc đang đọc DB
CMD ["gunicorn", "-w", "1", "--threads", "4", "-b", "0.0.0.0:5000", "--timeout", "300", "forecast_v2.api:app"]
