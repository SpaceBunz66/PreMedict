"""retrain: refit model đang dùng bằng ngày mới, chấm lại tháng vừa qua; API chọn model train mới nhất."""
import json

import pandas as pd
import pytest

lgb = pytest.importorskip('lightgbm')
from forecast_v2 import production, retrain  # noqa: E402
from test_no_leakage import DAYS  # noqa: E402
from test_production import run  # noqa: E402, F401  (fixture: model và snapshot tổng hợp)


def test_model_dir_takes_latest_train_until(tmp_path, monkeypatch):
    def model(path, until):
        path.mkdir(parents=True)
        (path / 'manifest.json').write_text(json.dumps({'train_until': until}), encoding='utf-8')
        return path

    image, store = model(tmp_path / 'model', '2026-11-23'), tmp_path / 'store'
    monkeypatch.setattr(production, 'MODEL', image)
    monkeypatch.setenv('MODEL_DIR', str(tmp_path / 'prophet'))  # còn từ prophet-api cũ: bỏ qua
    monkeypatch.delenv('MODEL_STORE', raising=False)
    assert production.model_dir() == image
    monkeypatch.setenv('MODEL_STORE', str(store))
    assert production.model_dir() == image  # volume còn trống
    old = model(store / '20261101-020000', '2026-10-30')
    assert production.model_dir() == image  # image mới hơn bản trong volume
    new = model(store / '20270101-020000', '2026-12-30')
    (store / '.20270201-020000').mkdir()  # đang chép dở
    assert production.model_dir() == new and old.exists()


@pytest.fixture
def setup(run, tmp_path, monkeypatch):  # noqa: F811
    """Model trong image học tới 40 ngày trước ngày cuối, đã có một lần chấm trước; volume MODEL_STORE còn trống."""
    snap = run[3]
    base, store = snap.parent / 'model', tmp_path / 'store'
    store.mkdir()
    man = {'model': 'lgbm', 'train_until': f'{DAYS[-1] - pd.Timedelta(days=40):%Y-%m-%d}', 'lich_su': [{'cu': 1}]}
    (base / 'manifest.json').write_text(json.dumps(man), encoding='utf-8')
    monkeypatch.setattr(production, 'MODEL', base)
    monkeypatch.setenv('MODEL_STORE', str(store))
    monkeypatch.setattr(retrain, 'OUT', tmp_path / 'artifacts')
    return snap, base, store, man


def test_retrain_refits_and_scores(setup):
    snap, base, store, man = setup
    out = retrain.run(snap)
    assert [p.name for p in store.iterdir()] == [out.name] and production.model_dir() == store / out.name
    new = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    last = new['lich_su'][-1]
    until = pd.Timestamp(new['train_until'])
    assert new['train_lai_tu_dau'] == man['train_until'] and new['refit']['new_days'] == 30 and new['train_rows'] > 0
    # chấm horizon ngày tới gốc (model học tới 40 ngày trước): ngày model đang dùng chưa học, model refit sẽ học
    assert last['cham_den'] == new['train_until'] and last['cham_tu'] == f'{until - pd.Timedelta(days=29):%Y-%m-%d}'
    assert new['lich_su'][:-1] == man['lich_su'] and last['diem'] > 0
    assert last['wape_model'] == last['wape_model_image']  # model đang dùng chính là model trong image
    assert last['canh_bao'] == (last['wape_model'] >= last['wape_mean4'])
    for k in ('q10', 'q50', 'q90'):  # refit: giữ cây, đổi giá trị lá
        old, ref = (lgb.Booster(model_file=str(d / f'lgbm_{k}.txt')) for d in (base, out))
        assert old.num_trees() == ref.num_trees() and old.model_to_string() != ref.model_to_string()
    assert len(production.forecast(store / out.name, snap))  # API dự báo được bằng bản trong volume


@pytest.mark.parametrize('case', ['few_days', 'few_csyt', 'bad_forecast'])
def test_retrain_keeps_current_model(setup, monkeypatch, case):
    snap, base, store, man = setup
    if case == 'few_days':
        man['train_until'] = f'{DAYS[-1] - pd.Timedelta(days=13):%Y-%m-%d}'
        (base / 'manifest.json').write_text(json.dumps(man), encoding='utf-8')
    elif case == 'few_csyt':  # DB nạp thiếu
        monkeypatch.setattr(retrain, 'MIN_CSYT', 1.01)
    else:
        monkeypatch.setattr(production, 'forecast', lambda *a, **kw: pd.DataFrame({'q50': [float('nan')]}))
    with pytest.raises(RuntimeError):
        retrain.run(snap)
    assert not list(store.iterdir()) and production.model_dir() == base
