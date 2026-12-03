"""Job AI 01:00 hằng ngày, chép từ daily_ai_predict_job.py của prophet-api cũ; không dùng model của forecast_v2.

Mỗi tỉnh: lấy xã và ca bệnh từ API HOC (HOC_API_URL), gửi sang server AI dự báo dịch (PREDICT_API_URL, Bearer
PREDICT_TOKEN), lưu kết quả vào hoc.ai_prediction_logs (upsert theo ngày, tỉnh, bệnh). Frontend đọc lại qua
get_prediction_log (/hoc-user/api/prediction-logs). Cấu hình chỉ qua biến môi trường (code này lên GitHub public):
image trên GitLab đặt sẵn 2 URL như code cũ, PREDICT_TOKEN lấy từ secret của deployment.
Chỉ chạy khi WRITE_DB=1 như production.write_db: tắt thì không gọi server AI, không ghi gì.
"""
import json
import logging
import os
import threading
import time
from contextlib import closing
from datetime import datetime

import requests
import urllib3
from psycopg2.extras import Json

from forecast_v2 import extract, production

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)  # API HOC gọi với verify=False như code cũ
ENV = ('HOC_API_URL', 'PREDICT_API_URL', 'PREDICT_TOKEN')
_running = threading.Lock()


def provinces():
    """Tỉnh đang bật (get_province_list của code cũ)."""
    with closing(extract.connect()) as conn, conn.cursor() as cur:
        cur.execute('SELECT ma_tinh FROM hoc.config_tinh_dtm_kcb WHERE trang_thai = 1')
        return [r[0] for r in cur.fetchall()]


def get_predict_data_request(province_code):
    """Lấy dữ liệu wards và cases cho một province."""
    url = f"{os.environ['HOC_API_URL']}/hoc-user/api/predict-data-request?province={province_code}"
    try:
        response = requests.get(url, timeout=30, verify=False)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        logging.error(f"Lỗi khi lấy data request cho province {province_code}: {e}")
        return None


def call_ai_predict(payload):
    """Gọi API dự báo AI trực tiếp không qua proxy."""
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {os.environ['PREDICT_TOKEN']}",
        "ngrok-skip-browser-warning": "69420"
    }
    try:
        response = requests.post(os.environ['PREDICT_API_URL'], json=payload, headers=headers, timeout=60)
        # Nếu AI trả về 422 (Unprocessable Entity) thường là do không đủ data huấn luyện
        if response.status_code == 422:
            try:
                err_detail = response.json().get("detail", "Không đủ dữ liệu")
            except Exception:
                err_detail = response.text
            logging.warning(f"Bỏ qua do AI từ chối: {err_detail}")
            return None
        response.raise_for_status()
        return response.json()
    except requests.exceptions.HTTPError as err:
        logging.error(f"Lỗi HTTP khi gọi API dự báo AI: {err}")
        return None
    except Exception as e:
        logging.error(f"Lỗi kết nối API dự báo AI ({os.environ['PREDICT_API_URL']}): {e}")
        return None


def save_prediction_to_db(prediction_date, province_code, disease_code, response_data):
    """Lưu kết quả dự báo vào PostgreSQL (Upsert)."""
    try:
        with closing(production.connect_rw()) as conn, conn, conn.cursor() as cur:
            cur.execute("""
                INSERT INTO hoc.ai_prediction_logs (prediction_date, province_code, disease_code, response_data)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (prediction_date, province_code, disease_code)
                DO UPDATE SET response_data = EXCLUDED.response_data, created_at = CURRENT_TIMESTAMP
            """, (prediction_date, province_code, disease_code, Json(response_data)))
        logging.info(f"Đã lưu kết quả cho tỉnh {province_code}, bệnh {disease_code}, ngày {prediction_date}")
    except Exception as e:
        logging.error(f"Lỗi khi lưu DB cho tỉnh {province_code}, bệnh {disease_code}: {e}")


def run_daily_predict():
    if os.environ.get('WRITE_DB') != '1':
        logging.info('WRITE_DB tắt: bỏ qua job AI (không gọi server AI, không ghi hoc.ai_prediction_logs)')
        return
    missing = [v for v in ENV if not os.environ.get(v)]
    if missing:
        logging.error(f'Job AI: thiếu biến môi trường {", ".join(missing)}')
        return
    if not _running.acquire(blocking=False):  # lịch 01:00 và /predict/ai-job/trigger chồng nhau
        logging.warning('Job AI đang chạy: bỏ lần gọi này')
        return
    try:
        _run()
    finally:
        _running.release()


def _run():
    logging.info("--- BẮT ĐẦU CHẠY JOB DỰ BÁO AI HÀNG NGÀY ---")
    today_str = datetime.now().strftime("%Y-%m-%d")
    try:
        province_list = provinces()
        if not province_list:
            logging.warning("Danh sách tỉnh trống. Dừng job.")
            return
    except Exception as e:
        logging.error(f"Lỗi lấy danh sách tỉnh: {e}")
        return
    logging.info(f"Tìm thấy {len(province_list)} tỉnh cần chạy dự báo.")

    for province_code in province_list:
        logging.info(f"Đang xử lý tỉnh: {province_code}")
        data_req = get_predict_data_request(province_code)
        if not data_req:
            continue
        wards = data_req.get('wards', []) if isinstance(data_req, dict) else []
        if not isinstance(wards, list):
            wards = []
        # Chỉ lấy ca bệnh có ward_code thuộc danh sách xã/phường hợp lệ của tỉnh (như FE)
        valid_ward_codes = set(w.get('ward_code') for w in wards if isinstance(w, dict) and w.get('ward_code'))
        raw_cases = data_req.get('cases', []) if isinstance(data_req, dict) else []
        cases = []
        if isinstance(raw_cases, dict):
            for k, v_list in raw_cases.items():
                # Bỏ key "Tất cả" của API Java để không nhân đôi toàn bộ ca bệnh
                if str(k).strip() == "Tất cả" or str(k).strip().upper() == "ALL":
                    continue
                if isinstance(v_list, list):
                    cases += [c for c in v_list if isinstance(c, dict) and c.get('ward_code') in valid_ward_codes]
        elif isinstance(raw_cases, list):
            cases = [c for c in raw_cases if isinstance(c, dict) and c.get('ward_code') in valid_ward_codes]

        unique_diseases = list(set(c.get('disease_name') for c in cases if c.get('disease_name')))
        for disease in unique_diseases + ['ALL']:  # ALL: chạy tổng hợp
            logging.info(f"   -> Dự báo cho bệnh: {disease}")
            filtered_cases = cases if disease == 'ALL' else [c for c in cases if c.get('disease_name') == disease]
            if not filtered_cases:
                logging.info("   -> Bỏ qua vì không có ca bệnh nào.")
                continue
            payload = {
                "wards": wards,
                "cases": filtered_cases,
                "reference_date": today_str,
                "period_7d": "7",
                "period_30d": "30",
                "fetch_weather": True,
                "weather_override": None,
                "horizon_weeks": 4,
                "outbreak_threshold": 3
            }
            ai_res = call_ai_predict(payload)
            if ai_res:
                save_prediction_to_db(today_str, province_code, disease, ai_res)
            time.sleep(1)  # tránh gọi liên tục gây quá tải server AI
    logging.info("--- KẾT THÚC JOB DỰ BÁO AI HÀNG NGÀY ---")


def get_prediction_log(province_code, disease_code='ALL', prediction_date=None, ward_code=None):
    """Kết quả job AI đã lưu theo tỉnh, bệnh, ngày (mặc định ngày mới nhất); ward_code (khác 'ALL') lọc mảng wards.
    Chép từ read_pg.get_prediction_log, đọc qua kết nối READ ONLY."""
    if not province_code:
        raise ValueError("Cần có province_code")
    disease_code = disease_code or 'ALL'
    with closing(extract.connect()) as conn, conn.cursor() as cur:
        if prediction_date:
            cur.execute("""
                SELECT response_data FROM hoc.ai_prediction_logs
                WHERE province_code = %s AND disease_code = %s AND prediction_date = %s
                ORDER BY created_at DESC LIMIT 1
            """, (str(province_code), str(disease_code), str(prediction_date)))
        else:
            cur.execute("""
                SELECT response_data FROM hoc.ai_prediction_logs
                WHERE province_code = %s AND disease_code = %s
                ORDER BY prediction_date DESC, created_at DESC LIMIT 1
            """, (str(province_code), str(disease_code)))
        row = cur.fetchone()
    if not row:
        return None
    response_data = row[0]
    if isinstance(response_data, str):
        try:
            response_data = json.loads(response_data)
        except Exception:
            pass
    if ward_code and str(ward_code).upper() != 'ALL' and isinstance(response_data, dict):
        wards = response_data.get('wards', [])
        if isinstance(wards, list):
            response_data['wards'] = [w for w in wards if isinstance(w, dict) and (
                str(w.get('ward_code')) == str(ward_code) or str(w.get('ward_name')) == str(ward_code))]
    return response_data
