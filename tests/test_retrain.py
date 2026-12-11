"""retrain: chỉ thay model khi thi thử đạt; API chọn model train mới nhất."""
import json

import pandas as pd
import pytest

pytest.importorskip('lightgbm')
from forecast_v2 import backtest, features, production, retrain  # noqa: E402
from test_lgbm import FAST  # noqa: E402
from test_no_leakage import DAYS, inputs  # noqa: E402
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
    """Snapshot đã có feature (bỏ qua quality, facilities), model đang dùng học tới 40 ngày trước ngày cuối."""
    snap = run[3]
    base, store = snap.parent / 'model', tmp_path / 'store'
    store.mkdir()
    daily, report, static, *_ = inputs(False)
    long, st, _ = features.table(daily, report, static, None, None, FAST)
    long.to_parquet(snap / 'features.parquet', index=False)
    st.to_parquet(snap / 'features_static.parquet', index=False)
    man = {'model': 'lgbm', 'csyt': 2, 'train_until': f'{DAYS[-1] - pd.Timedelta(days=40):%Y-%m-%d}'}
    (base / 'manifest.json').write_text(json.dumps(man), encoding='utf-8')
    monkeypatch.setattr(production, 'MODEL', base)
    monkeypatch.setenv('MODEL_STORE', str(store))
    monkeypatch.setattr(backtest, 'ROOT', tmp_path)
    monkeypatch.setattr(backtest, 'static_csv', lambda snap, cfg, out: static.join(report).to_csv(out / 'static.csv'))
    for step in (retrain.quality, retrain.facilities, retrain.features):
        monkeypatch.setattr(step, 'run', lambda *a: None)
    return snap, base, store, man


def test_retrain_publishes_usable_model(setup, monkeypatch):
    snap, base, store, _ = setup
    monkeypatch.setattr(retrain, 'TOLERANCE', 100)  # model của fixture thật ra đã học cả các ngày đem thi
    out = retrain.run(snap)
    assert [p.name for p in store.iterdir()] == [out.name] and production.model_dir() == store / out.name
    man = json.loads((store / out.name / 'manifest.json').read_text(encoding='utf-8'))
    assert man['train_until'] == f'{DAYS[-1]:%Y-%m-%d}'
    assert man['retrain']['cutoff'] == f'{DAYS[-1] - pd.Timedelta(days=30):%Y-%m-%d}' and man['retrain']['points'] > 0
    assert len(production.forecast(store / out.name, snap))  # API dự báo được bằng bản trong volume


@pytest.mark.parametrize('case', ['worse', 'nan', 'few_csyt', 'few_days'])
def test_retrain_keeps_current_model(setup, monkeypatch, case):
    snap, base, store, man = setup
    if case in ('worse', 'nan'):
        new = 0.31 if case == 'worse' else float('nan')
        monkeypatch.setattr(retrain, 'compare', lambda *a: {'wape_current': 0.30, 'wape_new': new})
    else:
        man |= {'csyt': 3} if case == 'few_csyt' else {'train_until': f'{DAYS[-1] - pd.Timedelta(days=13):%Y-%m-%d}'}
        (base / 'manifest.json').write_text(json.dumps(man), encoding='utf-8')
    with pytest.raises(RuntimeError):
        retrain.run(snap)
    assert not list(store.iterdir()) and production.model_dir() == base
