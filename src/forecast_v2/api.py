"""API giữ hợp đồng prophet-api cũ (test.py của code cũ) cho các endpoint theo CSYT (plan §8); lõi là LightGBM.

Giữ nguyên request/response JSON và kiểu báo lỗi (HTTP 200 kèm 'error') của: GET /health, /provinces; POST
/predict/ma_csyt, /predict/datamart_csyt, /predict/datamart_csyt_all, /predict/daterange (khi có ma_csyt).
Endpoint cấp tỉnh (data_code, /train, A91, job theo xã) vẫn ở prophet-api cũ.

Dự báo tính sẵn cho mọi CSYT của model một lần mỗi ngày (production.forecast, ~5 phút: đọc DB + dựng feature), giữ
trong bộ nhớ; làm mới ở luồng nền khi sang ngày mới, trong lúc chờ vẫn trả bản cũ. Không có scheduler: request bất kỳ,
kể cả probe /health của k8s, khởi động việc làm mới. Chạy 1 process (gunicorn -w 1) để chỉ giữ một bản dự báo.
"""
import logging
import os
import shutil
import tempfile
import threading
import time
from contextlib import closing
from datetime import date
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request

from forecast_v2 import extract, production
from forecast_v2.extract import PREDICT_FIELDS

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
MODEL_DIR = Path(os.environ.get('MODEL_DIR', 'model'))
# Snapshot riêng của API (không phải data/): mỗi lần làm mới xóa snapshot cũ trong thư mục này
DATA = Path(os.environ.get('SERVE_DATA_DIR', Path(tempfile.gettempdir()) / 'forecast_v2_serve'))
# Lỗi thì 30 phút sau mới thử lại: mỗi lần làm mới đọc 2 năm DB prod (~3 phút) mà probe /health gọi 30 giây/lần
RETRY_SECONDS = 1800
app = Flask(__name__)

_state = {'day': None, 'fc': None, 'error': None}
_lock = threading.Lock()
_busy = threading.Event()


def _refresh():
    try:
        snap = extract.run(str(DATA / date.today().isoformat()), since=date.today().year - 2)
        fc = production.forecast(MODEL_DIR, snap, since=pd.Timestamp.today() - pd.Timedelta(days=730))
        _state.update(day=date.today(), fc=fc, error=None)
        for old in DATA.iterdir():
            if old != snap:
                shutil.rmtree(old, ignore_errors=True)
        logging.info(f'Dự báo mới: gốc {fc.attrs["cutoff"]:%d/%m/%Y}, {fc.csyt_id.nunique()} CSYT')
    except Exception as e:
        logging.exception('Làm mới dự báo lỗi')
        _state.update(error=str(e), failed=time.time())
    finally:
        _busy.clear()


def _kick():
    """Sang ngày mới (hoặc chưa có dự báo) thì làm mới ở luồng nền, một luồng một lúc; lần trước lỗi thì chờ RETRY_SECONDS."""
    with _lock:
        if (_state['day'] != date.today() and not _busy.is_set()
                and time.time() - _state.get('failed', 0) > RETRY_SECONDS):
            _busy.set()
            threading.Thread(target=_refresh, daemon=True).start()


def current():
    """Dự báo đang có (có thể của hôm qua trong lúc đang làm mới)."""
    _kick()
    if _state['fc'] is None:
        raise RuntimeError('Đang chuẩn bị dự báo (đọc DB và tính, khoảng 5 phút), thử lại sau'
                           + (f'. Lỗi lần trước: {_state["error"]}' if _state['error'] else ''))
    return _state['fc']


def _series(ma_tinh, csyt_id):
    fc = current()
    s = fc[fc.csyt_id == csyt_id]
    if s.empty:
        raise ValueError(f'ma_csyt={csyt_id} không có trong model LightGBM (CSYT này vẫn dự báo ở prophet-api)')
    if str(ma_tinh) != s.ma_tinh.iat[0]:
        raise ValueError(f'Không tồn tại ma_csyt={csyt_id} trong ma_tinh={ma_tinh}')
    return s, fc.attrs


def _build_csyt_forecast(ma_tinh, ma_csyt, periods):
    """Như _build_csyt_forecast của code cũ (cùng key); periods tối đa bằng horizon của model."""
    csyt_id = str(ma_csyt).strip() if ma_csyt is not None else None
    if not ma_tinh or not csyt_id:
        raise ValueError('Cần có ma_tinh và ma_csyt (hoặc csyt_id)')
    s, attrs = _series(ma_tinh, csyt_id)
    dates = sorted(s.ds.unique())
    if not 1 <= periods <= len(dates):
        raise ValueError(f'periods phải từ 1 tới {len(dates)} (horizon của model)')
    s = s[s.ds.isin(dates[:periods])]
    rows = production.wide(s).drop(columns=['ma_tinh', 'csyt_id']).to_dict(orient='records')
    n = int(attrs['rows'].get(csyt_id, 0))
    return s, {
        'ma_tinh': ma_tinh,
        'ma_csyt': csyt_id,
        'csyt_id': csyt_id,
        'periods': periods,
        'last_data_date': str(attrs['cutoff'].date()),
        'forecast_dates': [str(d.date()) for d in dates[:periods]],
        'train_info': {f: {'status': 'ok', 'rows': n} for f in PREDICT_FIELDS},
        'forecast_rows': rows,
    }


def _csyt_args(data):
    ma_csyt = data.get('ma_csyt') if data.get('ma_csyt') is not None else data.get('csyt_id')
    return data.get('ma_tinh'), ma_csyt, int(data.get('periods', 30))


@app.route('/health', methods=['GET'])
def health():
    _kick()  # probe của k8s: chuẩn bị dự báo ngay khi pod lên và làm mới mỗi ngày dù không có request
    return jsonify({'status': 'ok', 'message': 'API is running'})


@app.route('/provinces', methods=['GET'])
def get_provinces():
    try:
        with closing(extract.connect()) as conn, conn.cursor() as cur:  # giao dịch READ ONLY
            cur.execute('SELECT ma_tinh FROM hoc.config_tinh_dtm_kcb WHERE trang_thai = 1')
            return jsonify({'provinces': [r[0] for r in cur.fetchall()]})
    except Exception as e:
        return jsonify({'error': str(e)}), 200


@app.route('/predict/ma_csyt', methods=['POST'])
def predict_by_ma_csyt():
    ma_tinh, ma_csyt, periods = _csyt_args(request.json or {})
    if not ma_tinh or not ma_csyt:
        return jsonify({'error': 'Cần có ma_tinh và ma_csyt (hoặc csyt_id)'}), 200
    try:
        _, result = _build_csyt_forecast(ma_tinh, ma_csyt, periods)
        return jsonify({'message': 'Đã predict theo ma_csyt', **result})
    except Exception as e:
        logging.exception('predict/ma_csyt')
        return jsonify({'error': str(e)}), 200


@app.route('/predict/datamart_csyt', methods=['POST'])
def predict_datamart_csyt():
    ma_tinh, ma_csyt, periods = _csyt_args(request.json or {})
    if not ma_tinh or not ma_csyt:
        return jsonify({'error': 'Cần có ma_tinh và ma_csyt (hoặc csyt_id)'}), 200
    try:
        s, result = _build_csyt_forecast(ma_tinh, ma_csyt, periods)
        inserted = production.write_db(s)  # 0 khi WRITE_DB tắt
        return jsonify({'message': f'Đã predict và lưu {inserted} dòng vào dtm_hoc_kcb_theo_ngay_predict',
                        **result, 'inserted': inserted})
    except Exception as e:
        logging.exception('predict/datamart_csyt')
        return jsonify({'error': str(e)}), 200


@app.route('/predict/datamart_csyt_all', methods=['POST'])
def predict_datamart_csyt_all():
    data = request.json or {}
    periods = int(data.get('periods', 30))
    try:
        fc = current()
        if data.get('ma_tinh'):
            fc = fc[fc.ma_tinh == str(data['ma_tinh'])]
        if data.get('ma_csyt'):
            fc = fc[fc.csyt_id == str(data['ma_csyt'])]
        if fc.empty:
            return jsonify({'error': 'Không tìm thấy cặp (ma_tinh, csyt_id) nào'}), 200
        fc = fc[fc.ds.isin(sorted(fc.ds.unique())[:periods])]
        total = fc[['ma_tinh', 'csyt_id']].drop_duplicates().shape[0]
        threading.Thread(target=production.write_db, args=(fc,), daemon=True).start()
        return jsonify({'message': f'Đã khởi chạy dự báo ngầm cho {total} cặp (ma_tinh, csyt_id) thành công.',
                        'total': total, 'periods': periods, 'status': 'running'}), 202
    except Exception as e:
        logging.exception('predict/datamart_csyt_all')
        return jsonify({'error': str(e)}), 200


@app.route('/predict/daterange', methods=['POST'])
def predict_daterange():
    """Nhánh có ma_csyt của code cũ. Chỉ trả được ngày trong cửa sổ dự báo hiện tại (gốc + 1 … gốc + horizon):
    model không train lại theo request như Prophet cũ."""
    data = request.json or {}
    province, column = data.get('province'), data.get('column')
    target_date, start_date, end_date = data.get('target_date'), data.get('start_date'), data.get('end_date')
    ma_csyt = data.get('ma_csyt') or data.get('csyt_id')
    if ma_csyt in [None, '', -1, '-1', 'null', 'None']:
        return jsonify({'error': 'forecast_v2 chỉ dự báo theo ma_csyt; dự báo theo data_code vẫn ở prophet-api'}), 200
    try:
        if not province or not column:
            return jsonify({'error': 'Cần có province và column khi dự báo theo mã CSYT'}), 200
        if not target_date and not (start_date and end_date):
            return jsonify({'error': 'Cần có target_date hoặc (start_date và end_date)'}), 200
        if column not in PREDICT_FIELDS:
            return jsonify({'error': f'column phải là một trong {PREDICT_FIELDS}'}), 200
        csyt_id = str(ma_csyt).strip()
        s, _ = _series(province, csyt_id)
        s = s[s.field == column].set_index('ds')[['q50', 'q10', 'q90']].clip(lower=0).round(2)
        s.columns = ['yhat', 'yhat_lower', 'yhat_upper']
        if target_date:
            t = pd.to_datetime(target_date)
            if t not in s.index:
                return jsonify({'error': 'Không tìm thấy dự báo cho ngày này'}), 200
            r = s.loc[t]
            return jsonify({'province': province, 'column': column, 'target_date': target_date,
                            'predicted_value': float(r.yhat), 'yhat_lower': float(r.yhat_lower),
                            'yhat_upper': float(r.yhat_upper), 'ma_csyt': csyt_id})
        start, end = pd.to_datetime(start_date), pd.to_datetime(end_date)
        if start > end:
            return jsonify({'error': 'start_date phải nhỏ hơn hoặc bằng end_date'}), 200
        rows = s[(s.index >= start) & (s.index <= end)].reset_index().to_dict(orient='records')
        return jsonify({'province': province, 'column': column, 'start_date': start_date, 'end_date': end_date,
                        'forecasts': rows, 'ma_csyt': csyt_id})
    except Exception as e:
        logging.exception('predict/daterange')
        return jsonify({'error': str(e)}), 200

