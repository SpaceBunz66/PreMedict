"""Production: dự báo từ thư mục model (không train lại), đủ 20 chỉ tiêu của bảng dự báo, API giữ key JSON cũ."""
import json
import shutil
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
    """Model train trên dữ liệu tổng hợp, ghi như train-final; snapshot có đủ 20 chỉ tiêu (bhyt = tong / 2), thêm CSYT
    nhỏ 'c' ngoài model (tỉnh 25, 60 ngày cuối: 10 lượt ngày thường, 0 cuối tuần) và a91.parquet."""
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
    days = DAYS[-60:]
    small = pd.DataFrame({'csyt_id': 'c', 'ma_tinh': '25', 'ds': days,
                          **{f: np.where(days.dayofweek < 5, 10.0, 0.0) for f in FAST['fields']['direct']}})
    raw = pd.concat([daily, small], ignore_index=True)
    raw = raw.assign(time_id=raw.ds.dt.strftime('%Y%m%d').astype('int32'), bhyt=raw.tong / 2,
                     **{f: 0.0 for f in PREDICT_FIELDS if f not in raw and f != 'bhyt'})
    raw[['ma_tinh', 'csyt_id', 'time_id', *PREDICT_FIELDS]].to_parquet(snap / 'daily_2025.parquet', index=False)
    pd.DataFrame({'ma_tinh': ['24', '24', '24', '99'], 'csyt_id': ['a', 'a', 'a', 'zz'],
                  'ym': [202302, 202402, 202502, 202503], 'so_luong': [3.0, 6.0, 9.0, 12.0]}).to_parquet(snap / 'a91.parquet')
    return production.forecast(model, snap), lgbm.predict(model, df, fs, last, FAST), last, snap


def test_forecast_all_fields(run):
    fc, direct, last, _ = run
    assert fc.attrs['cutoff'] == last
    assert len(fc) == 3 * len(PREDICT_FIELDS) * FAST['features']['horizon'] and fc.q50.notna().all()
    direct[['csyt_id', 'field']] = direct.unique_id.str.split('|', expand=True)
    m = fc.merge(direct, on=['csyt_id', 'field', 'ds'])
    assert len(m) == 2 * 2 * FAST['features']['horizon']  # tong, luot_kham của 2 CSYT
    np.testing.assert_allclose(m.q50_x, m.q50_y, rtol=1e-6)  # chỉ tiêu model dự báo: đúng như lgbm.predict
    t = fc[fc.field == 'tong'].set_index(['csyt_id', 'ds'])
    b = fc[fc.field == 'bhyt'].set_index(['csyt_id', 'ds'])
    np.testing.assert_allclose(b.q50, t.q50 / 2, rtol=1e-6)  # suy ra theo tỉ lệ 28 ngày
    assert (fc[fc.field == 'tu_vong'].q50 == 0).all()


def test_model_csyt_without_usable_history(run, tmp_path):
    """CSYT có trong static.csv mà model không dự báo được, vẫn có lượt khám gần đây: dùng mean4, không làm hỏng cả lượt."""
    fc, *_, snap = run
    model = shutil.copytree(snap.parent / 'model', tmp_path / 'model')
    s = pd.read_csv(model / 'static.csv', dtype={'ma_tinh': str})
    c = s.iloc[[0]].assign(csyt_id='c', ma_tinh='25', **{k: False for k in s if k.startswith('use_')})
    pd.concat([s, c]).to_csv(model / 'static.csv', index=False)
    pd.testing.assert_frame_equal(production.forecast(model, snap), fc)


def test_batches_give_same_forecast(run, monkeypatch):
    """Dự báo theo lô CSYT (RAM pod 2 GB) ra đúng như dự báo cả bảng một lần."""
    fc, *_, snap = run
    monkeypatch.setattr(production, 'BATCH', 1)
    pd.testing.assert_frame_equal(production.forecast(snap.parent / 'model', snap), fc)


def test_model_csyt_without_recent_data_still_forecast(run, tmp_path):
    """CSYT của model mất số 28 ngày tới gốc (thường là lỗi nạp cả tỉnh): vẫn dự báo, tới khi job train lại bỏ khỏi
    static.csv, chỉ tiêu suy ra theo tỉ lệ của 28 ngày có số trước đó chứ không ra 0. CSYT ngoài model thì không
    (test_small_csyt_mean4_and_province)."""
    fc, *_, snap = run
    raw = pd.read_parquet(snap / 'daily_2025.parquet')
    stopped = (raw.csyt_id == 'b') & (raw.time_id > int(f'{DAYS[-1] - pd.Timedelta(days=28):%Y%m%d}'))
    (tmp_path / snap.name).mkdir()
    raw[~stopped].to_parquet(tmp_path / snap.name / 'daily_2025.parquet', index=False)
    out = production.forecast(snap.parent / 'model', tmp_path / snap.name)
    assert out.attrs['cutoff'] == fc.attrs['cutoff']  # b mất số trước gốc chứ gốc không lùi
    assert set(out.csyt_id) == {'a', 'b', 'c'} and (out[out.csyt_id == 'b'].q50 > 0).any()
    b = out[out.csyt_id == 'b'].pivot(index='ds', columns='field', values='q50')
    np.testing.assert_allclose(b.bhyt, b.tong / 2, rtol=1e-6)


def test_cutoff_day_skips_partial_tail_but_not_holiday():
    """Gốc dự báo: bỏ các ngày cuối đang nạp dở (< 85% số CSYT), nhưng ngày lễ ít CSYT báo cáo vẫn là ngày có số."""
    def daily(end, n):  # 20 CSYT báo cáo mỗi ngày từ 01/07/2025; n: {ngày: số CSYT báo cáo}
        days = pd.date_range('2025-07-01', end)
        k = np.array([n.get(f'{d:%Y-%m-%d}', 20) for d in days])
        return pd.DataFrame({'csyt_id': np.concatenate([np.arange(i) for i in k]).astype(str),
                             'ds': np.repeat(days, k), 'tong': 10.0})
    tail = daily('2025-11-28', {'2025-11-27': 14, '2025-11-28': 14})
    assert production.cutoff_day(tail, 0.85) == pd.Timestamp('2025-11-26')
    holiday = daily('2025-09-04', {'2025-09-02': 8, '2025-09-03': 14, '2025-09-04': 14})  # 02/09: Quốc khánh
    assert production.cutoff_day(holiday, 0.85) == pd.Timestamp('2025-09-02')


def test_wide_matches_old_table(run):
    w = production.wide(run[0])
    assert w.columns.tolist() == ['ma_tinh', 'csyt_id', 'time_id', *PREDICT_FIELDS]
    assert len(w) == 3 * FAST['features']['horizon'] and w.time_id.iloc[0] == int(f'{run[2] + pd.Timedelta(days=1):%Y%m%d}')


def test_write_db_off_by_default(run, monkeypatch):
    monkeypatch.delenv('WRITE_DB', raising=False)
    monkeypatch.setattr(production.extract.psycopg2, 'connect', lambda **kw: pytest.fail('không được kết nối DB'))
    assert production.write_db(run[0]) == 0


def test_write_db_locks_before_delete_insert(run, monkeypatch):
    sql, rows = [], []

    class Fake:  # kết nối giả: ghi lại thứ tự câu lệnh, không chạm DB
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def close(self): pass
        def cursor(self): return self
        def execute(self, q, args=None): sql.append(q)
        def copy_expert(self, q, buf): sql.append(q); rows.extend(buf.read().splitlines())

    monkeypatch.setenv('WRITE_DB', '1')
    for k in ('DB_HOST', 'DB_PORT', 'DB_NAME', 'DB_USER', 'DB_PASSWORD'):
        monkeypatch.setenv(k, '0')
    monkeypatch.setattr(production.extract, 'load_env', lambda *a: None)
    monkeypatch.setattr(production.extract.psycopg2, 'connect', lambda **kw: Fake())
    assert production.write_db(run[0]) == 3 * FAST['features']['horizon']
    assert [q.split()[0] for q in sql] == ['CREATE', 'COPY', 'ANALYZE', 'SELECT', 'DELETE', 'INSERT'] and 'advisory' in sql[3]
    assert len(rows) == 3 * FAST['features']['horizon'] and all(len(r.split(',')) == 3 + len(PREDICT_FIELDS) for r in rows)


def test_refresh_failure_waits_before_retry(monkeypatch):
    from forecast_v2 import api
    monkeypatch.setattr(api, '_state', {'day': None, 'fc': None, 'error': None, 'ai_day': date.today()})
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


def test_write_failure_retries_only_write(client, monkeypatch):
    from forecast_v2 import api
    monkeypatch.setattr(api.extract, 'run', lambda *a, **kw: pytest.fail('đọc DB lại khi chỉ lỗi bước ghi'))
    monkeypatch.setattr(api.production, 'write_db', lambda fc: 1 / 0)
    api._state['unwritten'] = True  # vừa có dự báo hôm nay
    api._refresh()
    assert api._state['unwritten'] and client.get('/health').get_json()['last_write'] is None
    started = []

    class Thread:
        def __init__(self, target, **kw): self.start = lambda: started.append(target)

    monkeypatch.setattr(api.threading, 'Thread', Thread)
    api._kick()
    assert not started  # vừa lỗi: chờ RETRY_SECONDS
    api._state['failed'] -= api.RETRY_SECONDS + 1
    api._kick()
    assert started == [api._refresh]
    monkeypatch.setattr(api.production, 'write_db', len)
    api._refresh()
    assert client.get('/health').get_json()['last_write'].startswith(str(date.today()))
    assert len(started) == 1  # ghi xong: /health không chạy lại nữa


@pytest.fixture
def client(run, monkeypatch):
    from forecast_v2 import api
    fc, *_, snap = run
    province_of = fc.drop_duplicates('csyt_id').set_index('csyt_id').ma_tinh
    monkeypatch.setattr(api, '_state', {'day': date.today(), 'fc': fc, 'attrs': fc.attrs,  # không đọc DB
                                        'pv': production.province(fc),
                                        'a91': production.a91(snap, province_of), 'error': None, 'ai_day': date.today()})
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


def test_api_errors_like_old(client, run, caplog):
    for body in ({'province': '25', 'ma_csyt': 'a', 'column': 'tong'}, {'province': '24', 'ma_csyt': 'a', 'column': 'x'}):
        r = client.post('/predict/daterange', json={**body, 'target_date': '2026-01-01'}).get_json()
        assert 'error' in r  # request sai: một dòng WARNING, không traceback
    assert [rec.levelname for rec in caplog.records] == ['WARNING'] * 2 and not any(rec.exc_info for rec in caplog.records)
    for body in ({'ma_tinh': '24'}, {'ma_tinh': '24', 'ma_csyt': 'zz'}, {'ma_tinh': '01', 'ma_csyt': 'a'}):
        r = client.post('/predict/ma_csyt', json=body)
        assert r.status_code == 200 and 'error' in r.get_json()
    for path in ('/predict/ma_csyt', '/predict/datamart_csyt', '/predict/datamart_csyt_all', '/predict'):  # periods sai kiểu
        for periods in (None, 'x'):
            r = client.post(path, json={'ma_tinh': '24', 'ma_csyt': 'a', 'province': '24', 'data_code': 'DTV_DASH_NGAY_LK',
                                        'column': 'luot_kham', 'periods': periods})
            assert r.status_code == 200 and 'error' in r.get_json(), (path, periods)
    assert client.get('/health').get_json() == {'status': 'ok', 'message': 'API is running', 'last_write': None,
                                                'model_train_until': None,  # manifest của test không có train_until
                                                'forecast_cutoff': str(run[0].attrs['cutoff'].date())}


def test_api_model_history(client):
    from forecast_v2 import api
    assert client.get('/model').get_json() == {'model_train_until': None, 'train_lai_tu_dau': None, 'canh_bao': False,
                                               'lich_su': []}  # model train lại từ đầu, chưa refit lần nào
    man = {'train_until': '2026-01-31', 'train_lai_tu_dau': '2025-12-31',
           'lich_su': [{'canh_bao': True}, {'wape_model': 0.3, 'wape_mean4': 0.4, 'canh_bao': False}]}
    api._state['attrs'] = api._state['attrs'] | {'model': man}  # client thay _state mỗi test
    assert client.get('/model').get_json() == {'model_train_until': '2026-01-31', 'train_lai_tu_dau': '2025-12-31',
                                               'canh_bao': False, 'lich_su': man['lich_su']}  # theo lần chấm mới nhất


def test_small_csyt_mean4_and_province(run):
    fc, _, last, _ = run
    c = fc[fc.csyt_id == 'c']
    assert (c.ma_tinh == '25').all() and c.ds.min() == last + pd.Timedelta(days=1)
    t = c[c.field == 'tong']
    np.testing.assert_allclose(t.q50, np.where(t.ds.dt.dayofweek < 5, 10, 0))  # trung bình 4 ngày cùng thứ
    assert (c[c.field == 'bhyt'].q50.to_numpy() == t.q50.to_numpy() / 2).all()
    pv = production.province(fc)
    tong = fc[fc.field == 'tong'].groupby(['ma_tinh', 'ds']).q50.sum()
    np.testing.assert_allclose(pv[pv.field == 'tong'].set_index(['ma_tinh', 'ds']).q50.loc[tong.index], tong)
    assert set(pv.ma_tinh) == {'24', '25'}


def test_a91_seasonal_mean(run):
    fc, *_, snap = run
    a = production.a91(snap, fc.drop_duplicates('csyt_id').set_index('csyt_id').ma_tinh).set_index(['ma_tinh', 'ds']).yhat
    assert a['24', '2026-02-01'] == 6.0 and a['99', '2026-03-01'] == 4.0  # (9+6+3)/3; 12/3 (zz: mã tỉnh của dòng)
    assert (a['25'] == 0).all() and len(a['24']) == 12


def test_api_province_like_old(client, run):
    fc, *_ = run
    pv = production.province(fc)
    tong = pv[(pv.ma_tinh == '24') & (pv.field == 'tong')].q50.to_numpy()
    r = client.post('/predict', json={'province': '24', 'data_code': 'DTV_DASH_NGAY_BHYT', 'column': 'ko_the',
                                      'periods': 3}).get_json()
    assert set(r) == {'province', 'data_code', 'column', 'forecasts'} and set(r['forecasts'][0]) == {'ds', 'yhat'}
    np.testing.assert_allclose([f['yhat'] for f in r['forecasts']], tong[:3] / 2, atol=0.01)  # ko_the = tong − bhyt
    r = client.post('/predict', json={'province': '24', 'data_code': 'A91', 'column': 'so_luong', 'periods': 2}).get_json()
    assert [f['yhat'] for f in r['forecasts']] == [6.0, 0.0]

    day = f'{run[2] + pd.Timedelta(days=3):%Y-%m-%d}'
    r = client.post('/predict/daterange', json={'province': '25', 'data_code': 'DTV_DASH_NGAY_LK', 'column': 'luot_kham',
                                                'target_date': day}).get_json()
    assert set(r) == {'province', 'column', 'target_date', 'predicted_value', 'yhat_lower', 'yhat_upper', 'data_code'}
    r = client.post('/predict/daterange', json={'province': '24', 'data_code': 'A91', 'column': 'so_luong',
                                                'start_date': '2026-02-15', 'end_date': '2026-04-20'}).get_json()
    assert [f['yhat'] for f in r['forecasts']] == [6.0, 0.0, 0.0] and set(r['forecasts'][0]) == {'ds', 'yhat'}

    r = client.post('/predict/datamart', json={'target_date': day}).get_json()
    assert r['dry_run'] and [x['province'] for x in r['results']] == ['24', '25']
    assert set(r['results'][1]['predicted_values']) == set(PREDICT_FIELDS) - {'dung_tuyen', 'trai_tuyen'}
    assert client.post('/train/all').get_json()['status'] == 'skipped'
    for body in ({'province': '24', 'data_code': 'X', 'column': 'y'}, {'province': '01', 'data_code': 'A91', 'column': 'so_luong'}):
        r = client.post('/predict', json=body)
        assert r.status_code == 200 and 'error' in r.get_json()


def test_ai_job_off_without_write_db_and_filters_cases(monkeypatch):
    from forecast_v2 import ai_job
    monkeypatch.delenv('WRITE_DB', raising=False)
    monkeypatch.setattr(ai_job.requests, 'get', lambda *a, **kw: pytest.fail('WRITE_DB tắt: không gọi API'))
    ai_job.run_daily_predict()

    class Resp:
        status_code = 200
        def __init__(self, body): self.body = body
        def raise_for_status(self): pass
        def json(self): return self.body

    wards = [{'ward_code': 'w1'}, {'ward_code': 'w2'}]
    cases = {'Tất cả': [{'ward_code': 'w1', 'disease_name': 'X'}] * 9,  # bị bỏ: tránh nhân đôi
             'X': [{'ward_code': 'w1', 'disease_name': 'X'}, {'ward_code': 'w9', 'disease_name': 'X'}],
             'Y': [{'ward_code': 'w2', 'disease_name': 'Y'}]}
    sent, saved = [], []
    for k, v in {'WRITE_DB': '1', 'HOC_API_URL': 'http://hoc', 'PREDICT_API_URL': 'http://ai', 'PREDICT_TOKEN': 't'}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(ai_job, 'provinces', lambda: ['24'])
    monkeypatch.setattr(ai_job.requests, 'get', lambda *a, **kw: Resp({'wards': wards, 'cases': cases}))
    monkeypatch.setattr(ai_job.requests, 'post', lambda url, json, **kw: sent.append(json) or Resp({'ok': 1}))
    monkeypatch.setattr(ai_job, 'save_prediction_to_db', lambda *a: saved.append(a[1:3]))
    monkeypatch.setattr(ai_job.time, 'sleep', lambda s: None)
    ai_job.run_daily_predict()
    assert sorted(saved) == [('24', 'ALL'), ('24', 'X'), ('24', 'Y')]
    assert sorted(len(p['cases']) for p in sent) == [1, 1, 2]  # w9 không thuộc tỉnh; ALL = X + Y
