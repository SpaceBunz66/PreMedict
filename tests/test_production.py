"""Production: dự báo từ thư mục model (không train lại), đủ 20 chỉ tiêu của bảng dự báo, API giữ key JSON cũ."""
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip('lightgbm')
from forecast_v2 import features, production  # noqa: E402
from forecast_v2.extract import PREDICT_FIELDS  # noqa: E402
from forecast_v2.metrics import H_LABELS  # noqa: E402
from forecast_v2.models import lgbm  # noqa: E402
from test_lgbm import FAST  # noqa: E402
from test_no_leakage import DAYS, inputs  # noqa: E402


@pytest.fixture(scope='module')
def run(tmp_path_factory):
    """Model train trên dữ liệu tổng hợp, ghi như train-final; snapshot có đủ 20 chỉ tiêu (bhyt = tong / 2)."""
    tmp = tmp_path_factory.mktemp('prod')
    daily, report, static, *_ = inputs(False)
    long, st, last = features.table(daily, report, static, None, None, FAST)
    df, fs = features.fold(long, st, daily, last, FAST)
    model = tmp / 'model'
    model.mkdir()
    lgbm.forecast(df, fs, last, FAST, save_to=model)
    (model / 'config.yaml').write_text(yaml.safe_dump(FAST), encoding='utf-8')
    (model / 'manifest.json').write_text(json.dumps({'model': 'lgbm'}), encoding='utf-8')
    static.join(report).to_csv(model / 'static.csv')
    pd.DataFrame({'model': 'lgbm', 'h': H_LABELS, 'lo': 1.0, 'hi': 1.0}).to_csv(model / 'interval_factors_lgbm.csv',
                                                                                 index=False)
    snap = tmp / f'{DAYS[-1] + pd.Timedelta(days=1):%Y-%m-%d}'
    snap.mkdir()
    raw = daily.assign(time_id=daily.ds.dt.strftime('%Y%m%d').astype('int32'), bhyt=daily.tong / 2,
                       **{f: 0.0 for f in PREDICT_FIELDS if f not in daily and f != 'bhyt'})
    raw[['ma_tinh', 'csyt_id', 'time_id', *PREDICT_FIELDS]].to_parquet(snap / 'daily_2025.parquet', index=False)
    return production.forecast(model, snap), lgbm.predict(model, df, fs, last, FAST), last


def test_forecast_all_fields(run):
    fc, direct, last = run
    assert fc.attrs['cutoff'] == last
    assert len(fc) == 2 * len(PREDICT_FIELDS) * FAST['features']['horizon'] and fc.q50.notna().all()
    direct[['csyt_id', 'field']] = direct.unique_id.str.split('|', expand=True)
    m = fc.merge(direct, on=['csyt_id', 'field', 'ds'])
    assert len(m) == 2 * 2 * FAST['features']['horizon']  # tong, luot_kham của 2 CSYT
    np.testing.assert_allclose(m.q50_x, m.q50_y, rtol=1e-6)  # chỉ tiêu model dự báo: đúng như lgbm.predict
    t = fc[fc.field == 'tong'].set_index(['csyt_id', 'ds'])
    b = fc[fc.field == 'bhyt'].set_index(['csyt_id', 'ds'])
    np.testing.assert_allclose(b.q50, t.q50 / 2, rtol=1e-6)  # suy ra theo tỉ lệ 28 ngày
    assert (fc[fc.field == 'tu_vong'].q50 == 0).all()


def test_wide_matches_old_table(run):
    w = production.wide(run[0])
    assert w.columns.tolist() == ['ma_tinh', 'csyt_id', 'time_id', *PREDICT_FIELDS]
    assert len(w) == 2 * FAST['features']['horizon'] and w.time_id.iloc[0] == int(f'{run[2] + pd.Timedelta(days=1):%Y%m%d}')


def test_write_db_off_by_default(run, monkeypatch):
    monkeypatch.delenv('WRITE_DB', raising=False)
    monkeypatch.setattr(production.psycopg2, 'connect', lambda **kw: pytest.fail('không được kết nối DB'))
    assert production.write_db(run[0]) == 0


def test_write_db_locks_before_delete_insert(run, monkeypatch):
    sql = []

    class Fake:  # kết nối giả: ghi lại thứ tự câu lệnh, không chạm DB
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def close(self): pass
        def cursor(self): return self
        def execute(self, q, args=None): sql.append(q)

    monkeypatch.setenv('WRITE_DB', '1')
    for k in ('DB_HOST', 'DB_PORT', 'DB_NAME', 'DB_USER', 'DB_PASSWORD'):
        monkeypatch.setenv(k, '0')
    monkeypatch.setattr(production.extract, 'load_env', lambda *a: None)
    monkeypatch.setattr(production.psycopg2, 'connect', lambda **kw: Fake())
    monkeypatch.setattr(production, 'execute_values', lambda cur, q, rows: sql.append(q))
    assert production.write_db(run[0]) == 2 * FAST['features']['horizon']
    assert [q.split()[0] for q in sql] == ['SELECT', 'DELETE', 'INSERT'] and 'advisory' in sql[0]


def test_refresh_failure_waits_before_retry(monkeypatch):
    from forecast_v2 import api
    monkeypatch.setattr(api, '_state', {'day': None, 'fc': None, 'error': None})
    monkeypatch.setattr(api.extract, 'run', lambda *a, **kw: 1 / 0)
    api._busy.set()
    api._refresh()  # như luồng nền do _kick mở
    started = []

    class Thread:
        def __init__(self, **kw): pass
        def start(self): started.append(1)

    monkeypatch.setattr(api.threading, 'Thread', Thread)
    api._kick()
    assert not started and 'division' in api._state['error']  # vừa lỗi: không đọc DB lại ngay
    api._state['failed'] -= api.RETRY_SECONDS + 1
    api._kick()
    assert started == [1]
    api._busy.clear()


@pytest.fixture
def client(run, monkeypatch):
    from forecast_v2 import api
    monkeypatch.setattr(api, '_state', {'day': date.today(), 'fc': run[0], 'error': None})  # không đọc DB
    monkeypatch.delenv('WRITE_DB', raising=False)
    return api.app.test_client()


def test_api_keeps_old_contract(client, run):
    r = client.post('/predict/ma_csyt', json={'ma_tinh': '24', 'ma_csyt': 'a', 'periods': 7}).get_json()
    assert set(r) == {'message', 'ma_tinh', 'ma_csyt', 'csyt_id', 'periods', 'last_data_date', 'forecast_dates',
                      'train_info', 'forecast_rows'}
    assert len(r['forecast_rows']) == 7 and set(r['forecast_rows'][0]) == {'time_id', *PREDICT_FIELDS}
    assert set(r['train_info']) == set(PREDICT_FIELDS) and set(r['train_info']['tong']) == {'status', 'rows'}

    r = client.post('/predict/datamart_csyt', json={'ma_tinh': '24', 'csyt_id': 'a'}).get_json()
    assert r['inserted'] == 0 and len(r['forecast_rows']) == 30  # WRITE_DB tắt

    day = f'{run[2] + pd.Timedelta(days=3):%Y-%m-%d}'
    r = client.post('/predict/daterange', json={'province': '24', 'ma_csyt': 'a', 'column': 'tong', 'target_date': day})
    assert set(r.get_json()) == {'province', 'column', 'target_date', 'predicted_value', 'yhat_lower', 'yhat_upper',
                                 'ma_csyt'}
    r = client.post('/predict/daterange', json={'province': '24', 'ma_csyt': 'a', 'column': 'tong',
                                                'start_date': day, 'end_date': day}).get_json()
    assert len(r['forecasts']) == 1 and set(r['forecasts'][0]) == {'ds', 'yhat', 'yhat_lower', 'yhat_upper'}


def test_api_errors_like_old(client):
    for body in ({'ma_tinh': '24'}, {'ma_tinh': '24', 'ma_csyt': 'zz'}, {'ma_tinh': '01', 'ma_csyt': 'a'}):
        r = client.post('/predict/ma_csyt', json=body)
        assert r.status_code == 200 and 'error' in r.get_json()
    assert client.get('/health').get_json() == {'status': 'ok', 'message': 'API is running'}
