"""LightGBM direct: mẫu train chỉ nhìn tới cutoff, tra cứu đúng ngày, dự báo không đổi khi đổi dữ liệu sau cutoff."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip('lightgbm')
from forecast_v2.models import lgbm  # noqa: E402
from test_no_leakage import CFG, CUT, build  # noqa: E402  (dùng lại dữ liệu tổng hợp của test leakage)

# Tham số cố định, không theo Optuna: trial 18 (num_leaves 163, min_data_in_leaf 75) quá khớp 4 chuỗi tổng hợp (WAPE
# 0,09–0,32 tùy lr, sai ở các thứ Sáu sau SPIKE) nên test học chuỗi tuần chỉ còn đo tham số, không đo code.
FAST = CFG | {'models': {'lgbm': CFG['models']['lgbm'] | {
    'rounds': 60, 'interval_rounds': 30,
    'params': CFG['models']['lgbm']['params'] | {
        'learning_rate': 0.1, 'num_leaves': 63, 'min_data_in_leaf': 200, 'feature_fraction': 0.8, 'bagging_fraction': 0.7,
        'lambda_l2': 1.0, 'tweedie_variance_power': 1.5, 'deterministic': True, 'num_threads': 1}}}}
H = CFG['features']['horizon']


def test_design_lookups():
    _, df, st, _ = build(False)
    X, y, lv, train, pred, keys = lgbm.design(df, st, CUT, H, 2)
    assert (keys.ds[train] <= CUT).all() and np.isfinite(y[train]).all()
    assert pred.sum() == st.unique_id.nunique() * H and (keys.ds[pred] > CUT).all()

    s = df.set_index(['unique_id', 'ds'])
    row = np.flatnonzero(pred & (keys.unique_id == 'a|tong') & (keys.ds == CUT + pd.Timedelta(days=9)))[0]
    level = s.y.where(s.available_mask > 0)['a|tong'][CUT - pd.Timedelta(days=27):CUT].mean()  # bỏ SPIKE (mask 0)
    assert np.isclose(lv[row], level)
    assert np.isclose(X.same_weekday[row] * level, s.y[('a|tong', CUT + pd.Timedelta(days=9 - 14))])  # h = 9: lùi 14 ngày
    assert np.isclose(X.last_year[row] * level, s.y[('a|tong', CUT + pd.Timedelta(days=9 - 364))])
    assert np.isclose(X.lag0[row] * level, s.y[('a|tong', CUT)]) and X.h[row] == 9


def test_train_ids_limit_training_not_prediction():
    _, df, st, _ = build(False)
    ids = st.unique_id.unique()
    _, _, _, train, pred, keys = lgbm.design(df, st, CUT, H, 2, train_ids=ids[:1])
    assert set(keys.unique_id[train]) == {ids[0]} and pred.sum() == len(ids) * H


def test_new_days_keep_only_recent_targets():
    _, df, st, _ = build(False)
    *_, train, pred, keys = lgbm.design(df, st, CUT, H, 2)
    *_, new_train, new_pred, new_keys = lgbm.design(df, st, CUT, H, 2, new_days=10)
    recent = keys[train][keys.ds[train] > CUT - pd.Timedelta(days=10)]  # sai điều kiện: refit dựng mẫu 450 ngày, hết RAM
    pd.testing.assert_frame_equal(new_keys[new_train].reset_index(drop=True), recent.reset_index(drop=True))
    pd.testing.assert_frame_equal(new_keys[new_pred].reset_index(drop=True), keys[pred].reset_index(drop=True))


def test_refit_keeps_category_codes(tmp_path, monkeypatch):
    _, df, st, _ = build(False)
    lgbm.forecast(df, st, CUT, FAST, save_to=tmp_path)
    out = tmp_path / 'refit'
    out.mkdir()
    monkeypatch.setattr(lgbm, 'REFIT_DECAY', 1.0)  # lá giữ nguyên: model sau refit phải dự báo y hệt model cũ
    one = df[df.unique_id == 'a|tong']  # tháng chỉ có một chuỗi: thiếu category (field, CSYT) của các chuỗi khác
    assert lgbm.update(tmp_path, one, st, CUT, FAST, 30, out) > 0
    pd.testing.assert_frame_equal(lgbm.predict(out, df, st, CUT, FAST), lgbm.predict(tmp_path, df, st, CUT, FAST))
    for k in ('q10', 'q50', 'q90'):  # model refit lưu danh mục của dữ liệu đem refit: phải trùng danh mục lúc train
        old, new = (lgbm.lgb.Booster(model_file=str(d / f'lgbm_{k}.txt')).pandas_categorical for d in (tmp_path, out))
        assert new == old


def test_forecast_ignores_data_after_cutoff():
    out = []
    for perturb in (False, True):
        _, df, st, _ = build(perturb)
        out.append(lgbm.forecast(df, st, CUT, FAST))
    a, b = out
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 4 * H and (a.q10 <= a.q50).all() and (a.q50 <= a.q90).all() and (a.q10 >= 0).all()

    _, df, _, _ = build(False)
    e = a.merge(df[df.available_mask > 0], on=['unique_id', 'ds'])
    assert (e.q50 - e.y).abs().sum() / e.y.sum() < 0.1  # chuỗi tuần đều 40/20/5: phải học được


def test_saved_models_reproduce_forecast(tmp_path):
    _, df, st, _ = build(False)
    out = lgbm.forecast(df, st, CUT, FAST, save_to=tmp_path)
    again = lgbm.predict(tmp_path, df, st, CUT, FAST)  # production: nạp model, không train
    pd.testing.assert_frame_equal(out, again, rtol=1e-6)


def test_q50_not_sorted_into_interval(monkeypatch):
    """Ngày lễ q50 (tweedie) hay thấp hơn q10, q10 có lúc trên q90: giữ q50 của tweedie, khoảng dời theo q50."""
    class Stub:
        def __init__(self, v, n):
            self.v, self.n = v, n
        def predict(self, X):
            return np.full(len(X), self.v)
        def feature_importance(self, kind):
            return np.zeros(self.n)
    v = {0.5: 0.3, 0.1: 0.5, 0.9: 0.4}  # theo alpha: q50 < q90 < q10; sắp xếp: 0,3 · 0,4 · 0,5
    monkeypatch.setattr(lgbm, '_fit', lambda data, objective, alpha, *a: Stub(v[alpha], data.data.shape[1]))
    _, df, st, _ = build(False)
    out = lgbm.forecast(df, st, CUT, FAST)
    np.testing.assert_allclose(out.q10 / out.q50, 0.2 / 0.3)  # q50 0,3, khoảng 0,3 ∓ 0,1 (sắp xếp: q50 0,4)
    np.testing.assert_allclose(out.q90 / out.q50, 0.4 / 0.3)


def test_design_min_h():
    """Dự báo xa (train-far): mẫu train và mẫu dự báo chỉ có h = min_h..horizon; tra cứu vẫn đúng ngày."""
    _, df, st, _ = build(False)
    X, y, lv, train, pred, keys = lgbm.design(df, st, CUT, H, 2, min_h=5)
    assert X.h.min() == 5 and pred.sum() == st.unique_id.nunique() * (H - 4)
    assert (keys.ds[pred] >= CUT + pd.Timedelta(days=5)).all() and (keys.ds[train] <= CUT).all()
    row = np.flatnonzero(pred & (keys.unique_id == 'a|tong') & (keys.ds == CUT + pd.Timedelta(days=9)))[0]
    assert np.isclose(X.same_weekday[row] * lv[row], df.set_index(['unique_id', 'ds']).y[('a|tong', CUT - pd.Timedelta(days=5))])


def test_drop_feature_groups():
    _, df, st, _ = build(False)
    full = lgbm.design(df, st, CUT, H, 2)[0]
    X, _, lv, _, pred, keys = lgbm.design(df, st, CUT, H, 2, drop=('holiday', 'weather', 'clim'))
    gone = [k for k in full if k in lgbm.HOLIDAY or k.startswith(('w_', 'clim_'))]
    assert gone and set(X.columns) == set(full.columns) - set(gone)
    d = CUT + pd.Timedelta(days=9)
    row = np.flatnonzero(pred & (keys.unique_id == 'a|tong') & (keys.ds == d))[0]
    assert np.isclose(X.last_year[row] * lv[row], df.set_index(['unique_id', 'ds']).y[('a|tong', d - pd.Timedelta(days=364))])
    with pytest.raises(ValueError):
        lgbm.design(df, st, CUT, H, 2, drop=('nope',))


def test_no_weather_snapshot_equals_dropped_weather():
    """Production bỏ ERA5: snapshot không có bước weather cho đúng ma trận như bỏ nhóm weather, clim ở snapshot có khí
    tượng; config còn cần khí tượng thì báo lỗi thay vì train thiếu feature."""
    from forecast_v2 import features
    from test_no_leakage import inputs
    daily, report, static, _, _ = inputs(False)
    long, st, _ = features.table(daily, report, static, None, None, CFG)
    assert not any(k.startswith(('w_', 'clim_')) for k in long)
    df, fs = features.fold(long, st, daily, CUT, CFG)
    with pytest.raises(ValueError, match='weather'):
        lgbm.design(df, fs, CUT, H, 2)
    _, dw, sw, _ = build(False)
    for a, b in zip(lgbm.design(df, fs, CUT, H, 2, drop=('weather', 'clim')),
                    lgbm.design(dw, sw, CUT, H, 2, drop=('weather', 'clim'))):
        (pd.testing.assert_frame_equal if isinstance(a, pd.DataFrame) else np.testing.assert_array_equal)(a, b)

def test_tune_folds_use_config_drop(monkeypatch):
    """tune dựng mẫu bằng features.drop của config như train-final: snapshot không có khí tượng vẫn tune được."""
    pytest.importorskip('optuna')
    from forecast_v2 import features, tune
    from test_no_leakage import inputs
    daily, report, static, _, _ = inputs(False)
    long, st, _ = features.table(daily, report, static, None, None, CFG)
    monkeypatch.setattr(tune.backtest, 'load', lambda *a: (st, long, daily))
    cfg = CFG | {'backtest': CFG['backtest'] | {'smoke': CFG['backtest']['smoke'] | {'cutoffs': [f'{CUT:%Y-%m-%d}']}}}
    (Xt, *_), = tune.folds(None, cfg, smoke=True)
    assert len(Xt) and not any(k.startswith(('w_', 'clim_')) for k in Xt)
