"""API thay prophet-api cũ (test.py của code cũ); lõi là LightGBM (plan §8).

Giữ nguyên request/response JSON và kiểu báo lỗi (HTTP 200 kèm 'error') của mọi endpoint cũ:
- theo CSYT: /predict/ma_csyt, /predict/datamart_csyt, /predict/datamart_csyt_all, /predict/daterange (có ma_csyt);
- cấp tỉnh: /predict, /predict/daterange (data_code), /predict/datamart = tổng dự báo CSYT trong tỉnh (production.province),
  A91 theo tháng (production.a91);
- job AI và log của nó (ai_job.py): /predict/ai-job/trigger, /api/predict/result, /hoc-user/api/prediction-logs;
- /health, /provinces; /train, /train/all không còn việc gì (model train bằng job hằng tháng, retrain.py).

Dự báo tính sẵn một lần mỗi ngày (production.forecast, ~5 phút: đọc DB + dựng feature), giữ trong bộ nhớ; làm mới ở
luồng nền khi sang ngày mới, trong lúc chờ vẫn trả bản cũ, xong thì ghi bảng dự báo CSYT (WRITE_DB=1; thay job 2 ngày/lần
của code cũ). Không có scheduler: request bất kỳ, kể cả probe /health của k8s, khởi động việc làm mới và job AI lúc
01:00. Chạy 1 process (gunicorn -w 1) để chỉ giữ một bản dự báo.
"""
import os

# Pod giới hạn 2 GB: Arrow (đọc/ghi parquet) cấp phát bằng malloc của hệ thống thay vì mimalloc riêng, để pandas dùng lại
# vùng Arrow vừa trả và malloc_trim cuối mỗi lượt trả được về hệ điều hành (giả lập 3 ngày: đỉnh 1,9 → 1,7 GB, RSS giữa
# các lượt 1,0 → 0,5 GB). Arrow chọn pool một lần lúc nạp nên phải đặt trước mọi import kéo theo pyarrow (pandas).
os.environ.setdefault('ARROW_DEFAULT_MEMORY_POOL', 'system')

import logging
import shutil
import tempfile
import threading
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from flask import Flask, g, jsonify, request

from forecast_v2 import ai_job, extract, production
from forecast_v2.extract import PREDICT_FIELDS
from forecast_v2.perf import peak_rss_gb, release_memory

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
# Snapshot riêng của API (không phải data/): mỗi lần làm mới xóa snapshot cũ trong thư mục này
DATA = Path(os.environ.get('SERVE_DATA_DIR', Path(tempfile.gettempdir()) / 'forecast_v2_serve'))
# Lỗi thì 30 phút sau mới thử lại: mỗi lần làm mới đọc 2 năm DB prod (~3 phút) mà probe /health gọi 30 giây/lần.
# Chỉ lỗi bước ghi DB thì lần sau chỉ ghi lại, không đọc DB và tính lại.
RETRY_SECONDS = 1800
# Cột (data_code, column) của API cấp tỉnh cũ theo chỉ tiêu: SQL data_view DTV_DASH_NGAY_* (DB UserManagement) lấy tổng
# theo tỉnh của từng chỉ tiêu trong hoc.dtm_hoc_kcb_theo_ngay, riêng ko_the = tong − bhyt.
DASH = {
    'DTV_DASH_NGAY_BHYT': {'tong_hs': 'tong', 'co_the': 'bhyt', 'ko_the': {'tong': 1, 'bhyt': -1}},
    'DTV_DASH_NGAY_CC_TV': {'cap_cuu': 'cap_cuu', 'tu_vong': 'tu_vong'},
    'DTV_DASH_NGAY_DT_TT': {'dung_tuyen': 'dung_tuyen', 'trai_tuyen': 'trai_tuyen'},
    'DTV_DASH_NGAY_LK': {'luot_kham': 'luot_kham'},
    'DTV_DASH_NGAY_NOI_NGOAI_TRU': {'kham_benh': 'luot_kham', 'ngoai_tru': 'ngoai_tru', 'noi_tru': 'noi_tru'},
    'DTV_DASH_NGAY_TNTT': {'khong_ldo': 'tn_kxd', 'tn_giao_thong': 'tn_gt', 'tn_lao_dong': 'tn_ld', 'tn_duoi_nuoc': 'tn_dn',
                           'bong': 'tn_bg', 'baoluc_xungdot': 'tn_bl', 'tu_tu': 'tn_tt', 'ngo_doc_cac_loai': 'tn_nd',
                           'khac': 'tn_k', 'tong_so': 'tong'},
    'DTV_DASH_NGAY_VAO_RA': {'luot_vao': 'luot_vao', 'luot_ra': 'luot_ra'},
}
DATAMART_17 = [f for f in PREDICT_FIELDS if f not in ('dung_tuyen', 'trai_tuyen')]  # cột data_mart 17 (HOC_KCB_THEO_NGAY)
app = Flask(__name__)


@app.before_request
def _start_timer():
    g.t0 = time.perf_counter()


@app.after_request
def _log_time(resp):
    """[perf] thời gian xử lý trong server của mỗi request (không gồm mạng, hàng chờ gunicorn); bỏ /health (probe)."""
    if request.path != '/health':
        logging.info(f'[perf] {request.method} {request.path} {resp.status_code} '
                     f'{(time.perf_counter() - g.t0) * 1000:.1f} ms {resp.content_length or 0} B')
    return resp

# attrs: cutoff, rows, model của fc; unwritten: có dự báo mới chưa ghi xong DB; written: lần ghi DB thành công gần nhất
_state = {'day': None, 'fc': None, 'attrs': None, 'pv': None, 'a91': None, 'error': None, 'unwritten': False, 'written': None}
_lock = threading.Lock()
_busy = threading.Event()


def _refresh():
    """Đọc DB và tính dự báo hôm nay (đã có thì bỏ qua: lần trước chỉ lỗi bước ghi), rồi ghi DB."""
    try:
        today = date.today()  # lấy một lần: lượt chạy qua nửa đêm vẫn là của ngày bắt đầu, ngày mới làm lại
        if _state['day'] != today:
            t0 = time.perf_counter()
            snap = extract.run(str(DATA / today.isoformat()), since=today.year - 2)
            t1 = time.perf_counter()
            fc = production.forecast(production.model_dir(), snap, since=pd.Timestamp(today) - pd.Timedelta(days=production.SINCE_DAYS))
            # pandas chép sâu attrs ở mỗi phép cắt bảng; rows có ~10 nghìn mục nên mỗi request CSYT tốn thêm ~340 ms
            attrs, fc.attrs = fc.attrs, {}
            province_of = fc.drop_duplicates('csyt_id').set_index('csyt_id').ma_tinh
            _state.update(day=today, fc=fc, attrs=attrs, pv=production.province(fc),
                          a91=production.a91(snap, province_of), error=None, unwritten=True)
            t2 = time.perf_counter()
            for old in DATA.iterdir():
                if old != snap:
                    shutil.rmtree(old, ignore_errors=True)
            # [perf]: số đo của docs/plan_hieu_nang.md (grep "[perf]" trong log pod)
            logging.info(f'Dự báo mới: gốc {attrs["cutoff"]:%d/%m/%Y}, {fc.csyt_id.nunique()} CSYT, model học '
                         f'tới {attrs["model"].get("train_until")}. [perf] đọc DB '
                         f'{t1 - t0:.0f} s, dự báo {t2 - t1:.0f} s, RAM đỉnh {peak_rss_gb():.2f} GB')
            if (history := attrs['model'].get('lich_su')) and history[-1]['canh_bao']:
                logging.warning(f'Model không còn hơn mean4 (mức Prophet cũ): {history[-1]}. Nên train lại từ đầu (GET /model)')
        t3 = time.perf_counter()
        if production.write_db(_state['fc']):  # 0 khi WRITE_DB tắt
            _state['written'] = datetime.now().isoformat(timespec='seconds')
        _state['unwritten'] = False
        logging.info(f'[perf] ghi DB {time.perf_counter() - t3:.0f} s')
    except Exception as e:
        logging.exception('Làm mới dự báo lỗi')
        _state.update(error=str(e), failed=time.time())
    finally:
        _busy.clear()
        release_memory()  # không trả thì RAM đỉnh tăng qua mỗi ngày (4,3 → 5,8 GB sau 9 lần)


def _kick():
    """Sang ngày mới (hoặc chưa có dự báo, chưa ghi xong DB) thì chạy _refresh ở luồng nền, một luồng một lúc; lần trước
    lỗi thì chờ RETRY_SECONDS.
    01:00–01:59 chạy job AI một lần mỗi ngày như scheduler cũ (pod không chạy lúc đó thì ngày đó không có job)."""
    with _lock:
        now = datetime.now()
        if ((_state['day'] != now.date() or _state.get('unwritten')) and not _busy.is_set()
                and time.time() - _state.get('failed', 0) > RETRY_SECONDS):
            _busy.set()
            threading.Thread(target=_refresh, daemon=True).start()
        if now.hour == 1 and _state.get('ai_day') != now.date():
            _state['ai_day'] = now.date()
            threading.Thread(target=ai_job.run_daily_predict, daemon=True).start()


def current():
    """Dự báo đang có {fc: CSYT, pv: cấp tỉnh, a91} (có thể của hôm qua trong lúc đang làm mới)."""
    _kick()
    if _state['fc'] is None:
        raise RuntimeError('Đang chuẩn bị dự báo (đọc DB và tính, khoảng 5 phút), thử lại sau'
                           + (f'. Lỗi lần trước: {_state["error"]}' if _state['error'] else ''))
    return _state


class InputError(ValueError):
    """Request sai (mã/column/ngày không có trong dự báo): lỗi của bên gọi, log một dòng thay vì traceback."""


def _fail(where, e):
    if isinstance(e, InputError):
        logging.warning('%s: %s', where, e)
    else:
        logging.exception(where)
    return jsonify({'error': str(e)}), 200


def _series(ma_tinh, csyt_id):
    st = current()
    fc, attrs = st['fc'], st['attrs']
    ids = fc.csyt_id  # production.forecast sắp theo csyt_id: tìm nhị phân thay vì so chuỗi 2 triệu dòng (~74 ms)
    s = fc.iloc[ids.searchsorted(csyt_id):ids.searchsorted(csyt_id, side='right')]
    if s.empty:
        raise InputError(f'ma_csyt={csyt_id} không có lượt khám trong 28 ngày tới gốc dự báo nên không có dự báo')
    if str(ma_tinh) != s.ma_tinh.iat[0]:
        raise InputError(f'Không tồn tại ma_csyt={csyt_id} trong ma_tinh={ma_tinh}')
    return s, attrs


def _bounds(s):
    """(ds → q50, q10, q90) thành yhat, yhat_lower, yhat_upper ≥ 0; khoảng luôn chứa yhat (hiệu ko_the có thể đảo thứ tự)."""
    s = s.clip(lower=0)
    return pd.DataFrame({'yhat': s.q50, 'yhat_lower': s[['q10', 'q50']].min(axis=1),
                         'yhat_upper': s[['q90', 'q50']].max(axis=1)}).round(2)


def _csyt_daily(ma_tinh, csyt_id, column):
    if column not in PREDICT_FIELDS:
        raise InputError(f'column phải là một trong {PREDICT_FIELDS}')
    s, _ = _series(ma_tinh, csyt_id)
    return _bounds(s[s.field == column].set_index('ds')[['q50', 'q10', 'q90']])


def _province_daily(province, data_code, column):
    spec = DASH.get(data_code, {}).get(column)
    if spec is None:
        raise InputError(f'Không có data_code={data_code}, column={column}; có: '
                         + '; '.join(f'{k}: {", ".join(v)}' for k, v in DASH.items()) + '; A91: so_luong')
    pv = current()['pv']
    p = pv[pv.ma_tinh == str(province)]
    if p.empty:
        raise InputError(f'Không có dự báo cho tỉnh {province}')
    p = p.pivot(index='ds', columns='field', values=['q50', 'q10', 'q90'])
    weights = {spec: 1} if isinstance(spec, str) else spec
    return _bounds(sum(p.xs(f, axis=1, level='field') * k for f, k in weights.items()))


def _a91(province, column):
    """(tháng → yhat) A91 của tỉnh."""
    if column != 'so_luong':
        raise InputError('A91 chỉ có column so_luong')
    a = current()['a91']
    s = a[a.ma_tinh == str(province)].set_index('ds')[['yhat']]
    if s.empty:
        raise InputError(f'Không có dự báo A91 cho tỉnh {province}')
    return s


def _records(s):
    return s.rename_axis('ds').reset_index().to_dict(orient='records')


def _build_csyt_forecast(ma_tinh, ma_csyt, periods):
    """Như _build_csyt_forecast của code cũ (cùng key); periods tối đa bằng horizon của model."""
    csyt_id = str(ma_csyt).strip() if ma_csyt is not None else None
    if not ma_tinh or not csyt_id:
        raise InputError('Cần có ma_tinh và ma_csyt (hoặc csyt_id)')
    s, attrs = _series(ma_tinh, csyt_id)
    dates = sorted(s.ds.unique())
    if not 1 <= periods <= len(dates):
        raise InputError(f'periods phải từ 1 tới {len(dates)} (horizon của model)')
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
    _kick()  # probe của k8s: chuẩn bị dự báo ngay khi pod lên, làm mới mỗi ngày và chạy job AI dù không có request
    attrs = _state.get('attrs')
    return jsonify({'status': 'ok', 'message': 'API is running',
                    'forecast_cutoff': str(attrs['cutoff'].date()) if attrs else None,  # None: pod chưa có dự báo
                    'model_train_until': attrs['model'].get('train_until') if attrs else None,  # job refit mỗi tháng
                    'last_write': _state.get('written')})  # None: chưa ghi DB lần nào từ khi pod lên, hoặc WRITE_DB tắt


@app.route('/model', methods=['GET'])
def model_info():
    """Model đang dùng và WAPE chấm lại mỗi lần job refit hằng tháng (retrain.py). canh_bao: model không còn hơn mean4,
    tức đã tụt về mức Prophet cũ: nên train lại từ đầu trên máy dev (README mục 10)."""
    try:
        man = current()['attrs']['model']
    except Exception as e:
        return _fail('model', e)
    history = man.get('lich_su', [])
    return jsonify({'model_train_until': man.get('train_until'),
                    'train_lai_tu_dau': man.get('train_lai_tu_dau', man.get('train_until')),
                    'canh_bao': bool(history) and history[-1]['canh_bao'], 'lich_su': history})


@app.route('/provinces', methods=['GET'])
def get_provinces():
    try:
        return jsonify({'provinces': ai_job.provinces()})
    except Exception as e:
        return jsonify({'error': str(e)}), 200


@app.route('/train', methods=['POST'])
@app.route('/train/all', methods=['POST'])
def train():
    return jsonify({'message': 'Không train theo request: model LightGBM train lại bằng job hằng tháng',
                    'status': 'skipped'})


@app.route('/predict', methods=['POST'])
def predict():
    """Cấp tỉnh: periods ngày đầu của cửa sổ dự báo (A91: periods tháng từ tháng này), tối đa bằng cửa sổ."""
    data = request.json or {}
    province, data_code, column = data.get('province'), data.get('data_code'), data.get('column')
    try:
        periods = int(data.get('periods', 6))
        if not province or not data_code or not column:
            return jsonify({'error': 'Cần có province, data_code và column'}), 200
        s = _a91(province, column) if data_code == 'A91' else _province_daily(province, data_code, column)[['yhat']]
        return jsonify({'province': province, 'data_code': data_code, 'column': column,
                        'forecasts': _records(s.iloc[:periods])})
    except Exception as e:
        return _fail('predict', e)


@app.route('/predict/datamart', methods=['POST'])
def predict_datamart():
    """Như code cũ nhưng không ghi: code cũ chèn dòng dự báo (csyt_id = PREDICT_API) vào chính bảng số thật
    hoc.dtm_hoc_kcb_theo_ngay (DB prod chưa có dòng nào như vậy); forecast_v2 không ghi bảng số thật nên luôn dry_run."""
    data = request.json or {}
    province = data.get('province')
    target_date = data.get('target_date') or data.get('date')
    try:
        if not target_date:
            return jsonify({'error': 'Cần có target_date'}), 200
        if int(data.get('datamart_id', 17)) != 17:
            return jsonify({'error': 'Chỉ hỗ trợ datamart_id 17 (HOC_KCB_THEO_NGAY)'}), 200
        t = pd.to_datetime(target_date).normalize()
        pv = current()['pv']
        day = pv[pv.ds == t]
        if day.empty:
            return jsonify({'error': f'target_date phải trong cửa sổ dự báo {pv.ds.min():%Y-%m-%d} … {pv.ds.max():%Y-%m-%d}'}), 200
        w = day.pivot(index='ma_tinh', columns='field', values='q50').reindex(columns=DATAMART_17, fill_value=0)
        provinces = [str(province)] if province else list(w.index)
        if set(provinces) - set(w.index):
            return jsonify({'error': f'Không có dự báo cho tỉnh {province}'}), 200
        results = [{'province': p, 'time_id': int(f'{t:%Y%m%d}'), 'saved_columns': DATAMART_17, 'unsupported_columns': [],
                    'predicted_values': w.loc[p].clip(lower=0).round(2).to_dict()} for p in provinces]
        return jsonify({'message': 'Đã predict datamart (dry_run)', 'datamart_id': 17, 'target_date': str(t.date()),
                        'table_name': 'hoc.dtm_hoc_kcb_theo_ngay', 'dry_run': True, 'rows_processed': len(results),
                        'results': results})
    except Exception as e:
        return _fail('predict/datamart', e)


@app.route('/predict/ma_csyt', methods=['POST'])
def predict_by_ma_csyt():
    try:
        _, result = _build_csyt_forecast(*_csyt_args(request.json or {}))
        return jsonify({'message': 'Đã predict theo ma_csyt', **result})
    except Exception as e:
        return _fail('predict/ma_csyt', e)


@app.route('/predict/datamart_csyt', methods=['POST'])
def predict_datamart_csyt():
    try:
        s, result = _build_csyt_forecast(*_csyt_args(request.json or {}))
        inserted = production.write_db(s)  # 0 khi WRITE_DB tắt
        return jsonify({'message': f'Đã predict và lưu {inserted} dòng vào dtm_hoc_kcb_theo_ngay_predict',
                        **result, 'inserted': inserted})
    except Exception as e:
        return _fail('predict/datamart_csyt', e)


@app.route('/predict/datamart_csyt_all', methods=['POST'])
def predict_datamart_csyt_all():
    data = request.json or {}
    try:
        periods = int(data.get('periods', 30))
        fc = current()['fc']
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
        return _fail('predict/datamart_csyt_all', e)


@app.route('/predict/ai-job/trigger', methods=['POST', 'GET'])
def trigger_ai_job():
    threading.Thread(target=ai_job.run_daily_predict, daemon=True).start()
    return jsonify({'message': 'Đã kích hoạt job dự báo AI ngầm thành công.', 'status': 'running'}), 200


@app.route('/api/predict/result', methods=['GET', 'POST'])
@app.route('/hoc-user/api/prediction-logs', methods=['GET', 'POST'])
def get_prediction_result_endpoint():
    """Kết quả job AI đã lưu (hoc.ai_prediction_logs). Params: province/province_code (bắt buộc), disease/disease_code
    (mặc định ALL), date/prediction_date (mặc định ngày mới nhất), ward_code/commune_code/commune (lọc mảng wards)."""
    data = (request.json or {}) if request.method == 'POST' else request.args.to_dict()
    province_code = data.get('province') or data.get('province_code')
    disease_code = data.get('disease') or data.get('disease_code') or 'ALL'
    if not province_code:
        return jsonify({'error': 'Cần truyền tham số province (mã tỉnh)'}), 400
    try:
        result = ai_job.get_prediction_log(province_code, disease_code, data.get('date') or data.get('prediction_date'),
                                           data.get('ward_code') or data.get('commune_code') or data.get('commune'))
        if not result:
            return jsonify({'error': f'Không tìm thấy dữ liệu dự báo cho tỉnh {province_code}, bệnh {disease_code}'}), 404
        return jsonify(result), 200
    except Exception as e:
        logging.exception('prediction-logs')
        return jsonify({'error': str(e)}), 500


@app.route('/predict/daterange', methods=['POST'])
def predict_daterange():
    """Như code cũ (theo ma_csyt, theo data_code, A91 theo tháng) nhưng chỉ trả được ngày trong cửa sổ dự báo hiện tại
    (gốc + 1 … gốc + horizon; A91: 12 tháng từ tháng này): model không train lại theo request như Prophet cũ."""
    data = request.json or {}
    province, data_code, column = data.get('province'), data.get('data_code'), data.get('column')
    target_date, start_date, end_date = data.get('target_date'), data.get('start_date'), data.get('end_date')
    ma_csyt = data.get('ma_csyt') or data.get('csyt_id')
    if ma_csyt in [None, '', -1, '-1', 'null', 'None']:
        ma_csyt = None
    try:
        if ma_csyt:
            if not province or not column:
                return jsonify({'error': 'Cần có province và column khi dự báo theo mã CSYT'}), 200
        elif not province or not data_code or not column:
            return jsonify({'error': 'Cần có province, data_code và column'}), 200
        if not target_date and not (start_date and end_date):
            return jsonify({'error': 'Cần có target_date hoặc (start_date và end_date)'}), 200
        monthly = data_code == 'A91' and not ma_csyt
        day = (lambda d: pd.to_datetime(d).replace(day=1)) if monthly else pd.to_datetime
        if ma_csyt:
            key = {'ma_csyt': str(ma_csyt).strip()}
            s = _csyt_daily(province, key['ma_csyt'], column)
        else:
            key = {'data_code': data_code}
            s = _a91(province, column) if monthly else _province_daily(province, data_code, column)
        out = {'province': province, 'column': column, **key}
        if target_date:
            t = day(target_date)
            if t not in s.index:
                return jsonify({'error': f'Không tìm thấy dự báo cho {"tháng" if monthly else "ngày"} này'}), 200
            r = s.loc[t]
            bounds = {} if monthly else {'yhat_lower': float(r.yhat_lower), 'yhat_upper': float(r.yhat_upper)}
            return jsonify({**out, 'target_date': target_date, 'predicted_value': float(r.yhat), **bounds})
        start, end = day(start_date), day(end_date)
        if start > end:
            return jsonify({'error': 'start_date phải nhỏ hơn hoặc bằng end_date'}), 200
        return jsonify({**out, 'start_date': start_date, 'end_date': end_date,
                        'forecasts': _records(s[(s.index >= start) & (s.index <= end)])})
    except Exception as e:
        return _fail('predict/daterange', e)
