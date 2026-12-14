"""Production (plan §8): dự báo bằng model train-final đóng trong image, không train lại; ghi DB như code cũ.

Đầu vào: thư mục model (lgbm_q10/q50/q90.txt, config.yaml, static.csv, interval_factors_lgbm.csv) và một snapshot
vừa extract. Đầu ra: bảng dài (ma_tinh, csyt_id, field, ds, q10, q50, q90) cho đủ 20 chỉ tiêu của hợp đồng
hoc.dtm_hoc_kcb_theo_ngay_predict (extract.PREDICT_FIELDS).
"""
import io
import json
import logging
import os
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from forecast_v2 import calendar_vn, clean, extract, features, metrics
from forecast_v2.extract import PREDICT_FIELDS
from forecast_v2.models import lgbm

TABLE = 'hoc.dtm_hoc_kcb_theo_ngay_predict'
BATCH = 700  # số CSYT mỗi lô của forecast: cả 2.800 CSYT một lần thì pod giới hạn 2 GB hết RAM
SINCE_DAYS = 730   # API và job refit chỉ đọc chừng này ngày: đủ cho mask và feature 365 ngày (RAM ~6 → ~2 GB)
MIN_SHARE = 0.85   # gốc dự báo: ngày cuối có ít nhất chừng này phần CSYT đã báo số (cutoff_day)
FEATURE_DAYS = 450  # feature tại gốc cần chừng này ngày trước đó (rolling 365, cùng kỳ năm trước ≤ 384 ngày quanh Tết)
# Model đóng trong image (/app/model). Không đọc env MODEL_DIR: deployment python-ai-predict còn MODEL_DIR=/app/models
# của prophet-api cũ (volume model Prophet, không có manifest.json).
MODEL = extract.ROOT / 'model'


def model_dir():
    """Model đang dùng: bản có train_until mới nhất trong số model đóng trong image (MODEL) và các bản job refit hằng tháng
    đã đưa vào volume MODEL_STORE/<giờ>/ (retrain.py). Quay lại bản trước: xóa thư mục mới nhất trong MODEL_STORE."""
    dirs = [MODEL]
    if store := os.environ.get('MODEL_STORE'):
        dirs += Path(store).glob('20*')
    return max(dirs, key=lambda d: (json.loads((d / 'manifest.json').read_text(encoding='utf-8'))['train_until'], d.name))


def load_model(model_dir):
    """(config lúc train, static theo CSYT kèm cột use_<chỉ tiêu>, manifest)."""
    cfg = yaml.safe_load((model_dir / 'config.yaml').read_text(encoding='utf-8'))
    static = pd.read_csv(model_dir / 'static.csv', index_col='csyt_id',
                         dtype={'csyt_id': str, 'ma_tinh': str, 'tuyen': str, 'hang': str})
    return cfg, static, json.loads((model_dir / 'manifest.json').read_text(encoding='utf-8'))


def cutoff_day(daily, min_share):
    """Gốc dự báo: ngày cuối có dữ liệu mà không đang nạp dở. DB prod trễ ~2 ngày: các ngày cuối chỉ 66–83% số CSYT
    đã báo cáo (snapshot 2026-12-01) mà vẫn qua ngưỡng 0,5 của last_data_day; ngày nghỉ lễ (ít CSYT báo cáo) không tính
    là nạp dở."""
    last = clean.last_data_day(daily)
    share = clean.reporting_share(daily)[:last]
    off = share.index.isin(calendar_vn.days_off(range(share.index[0].year, last.year + 1)))
    return share.index[(share >= min_share) | off].max()


def forecast(model_dir, snap, since=None, min_share=MIN_SHARE):
    """Dự báo horizon ngày sau gốc cho mọi CSYT có lượt khám trong 28 ngày tới gốc: CSYT trong static.csv bằng LightGBM,
    CSYT còn lại bằng mean4 (thay job dự báo mọi CSYT của prophet-api cũ). Chỉ tiêu model không dự báo (15/20 chỉ tiêu,
    hoặc chỉ tiêu quá nhỏ ở CSYT đó) = dự báo tong × tỉ lệ chỉ tiêu/tong của 28 ngày có số gần nhất tới gốc.
    since: chỉ đọc dữ liệu từ ngày này (production: 2 năm, đủ cho mask và feature 365 ngày; RAM ~6 → ~2 GB).

    shortcut: tỉ lệ cố định 28 ngày, không theo thứ hay mùa; đủ cho chỉ tiêu nhỏ, đổi sang model riêng nếu frontend cần.
    """
    cfg, static, man = load_model(model_dir)
    use = static[[f'use_{f}' for f in cfg['fields']['direct']]]
    # Pod giới hạn 2 GB: bỏ dòng toàn 0 khi đọc (nonzero) và xóa bảng trung gian ngay khi dùng xong (del)
    daily, _ = clean.merge_provinces(clean.load_raw(snap, since=since, nonzero=True))
    cutoff = cutoff_day(daily, min_share)
    if cutoff < pd.Timestamp.today().normalize() - pd.Timedelta(days=7):  # bình thường DB trễ ~2–4 ngày
        # Giữ gốc cũ (dự báo từ ngày chỉ 9–46% CSYT có số như 28/09–16/10/2026 còn tệ hơn) nhưng phải báo ra log
        logging.warning(f'Gốc dự báo {cutoff:%d/%m/%Y} cũ hơn 7 ngày: DB đang nạp thiếu, phần đầu dự báo là ngày đã qua')
    # Số ngày có dòng tới gốc, kể cả dòng toàn 0 (train_info.rows của API cũ). Đếm ngay đây, lúc chưa dựng bảng feature:
    # đếm 6,5 triệu cặp (CSYT, ngày) tốn ~0,3 GB tạm thời, ở cuối hàm thì chồng lên lúc RAM cao nhất.
    rows = clean.days_with_rows(snap, cutoff, since).to_dict()
    # Theo lô BATCH CSYT: mỗi CSYT dự báo độc lập (tháng gãy ETL, lỗ nạp theo tỉnh vẫn xét trên daily của mọi CSYT).
    parts = []
    for i in range(0, len(static), BATCH):
        long, st, _ = features.table(daily, use, static.iloc[i:i + BATCH], None, None, cfg,
                                     after=cutoff - pd.Timedelta(days=FEATURE_DAYS))
        df, fs = features.fold(long, st, daily, cutoff, cfg)
        del long
        parts.append(lgbm.predict(model_dir, df, fs, cutoff, cfg))
        del df
    fc = pd.concat(parts, ignore_index=True)
    del daily, parts
    fc = metrics.calibrate(fc.assign(model='lgbm', h=(fc.ds - cutoff).dt.days),
                           pd.read_csv(model_dir / 'interval_factors_lgbm.csv', index_col=[0, 1]))
    # Tách một lần mỗi chuỗi, không mỗi dòng: các dòng dùng chung một đối tượng chuỗi (fc nằm trong RAM pod cả ngày)
    uid = fc.unique_id.unique()
    split = pd.DataFrame(pd.Series(uid).str.split('|', expand=True).to_numpy(), index=uid)
    fc[['csyt_id', 'field']] = split.reindex(fc.unique_id).to_numpy()
    q = ['q10', 'q50', 'q90']

    hist, _ = clean.merge_provinces(clean.load_raw(snap, PREDICT_FIELDS, since=cutoff - pd.Timedelta(days=364), nonzero=True))
    hist = hist[hist.ds <= cutoff]
    recent = hist[hist.ds > cutoff - pd.Timedelta(days=28)]
    # CSYT của model mất số 28 ngày vẫn dự báo theo mức trước đó: thường là lỗi nạp cả tỉnh, không phải đóng cửa (01/12/2026:
    # 166 CSYT tỉnh 44, 12 cùng mất số 26–30/10). Lần train lại từ đầu kế tiếp (làm tay) bỏ khỏi static.csv CSYT mất số quá 30 ngày; job refit giữ nguyên static.csv.
    # Còn lượt khám mà model không dự báo: ~440 CSYT nhỏ (11% lượt, 30/10–26/11/2026) và CSYT của model bị fold bỏ
    small = recent[~recent.csyt_id.isin(fc.csyt_id) & recent.csyt_id.isin(recent.csyt_id[recent.tong > 0])]
    # Tỉ lệ trên 28 ngày có số (tong > 0) gần nhất trong 365 ngày, không phải 28 ngày lịch: 28 ngày lịch cho tỉ lệ 0 khi CSYT
    # mất số cả 28 ngày (01/12/2026: 166 CSYT trên có tong mà luot_vao = luot_ra = 0) và vọt khi chỉ còn vài ngày nạp dở
    # (luot_vao/tong tới 113 lần). Thử luot_vao trên tong thật, 46 gốc 2025–2026: WAPE median 0,068 → 0,060, xấu nhất 0,54 → 0,22.
    act = hist[hist.csyt_id.isin(fc.csyt_id) & (hist.tong > 0)].groupby('csyt_id').tail(28)  # hist đã xếp theo (csyt_id, ds)
    s = act.groupby('csyt_id')[PREDICT_FIELDS].sum().reindex(pd.Index(fc.csyt_id.unique(), name='csyt_id'), fill_value=0)
    ratio = s.div(s.tong, axis=0).where(s.tong > 0).fillna(0).rename_axis(columns='field')
    ratio = ratio.stack(future_stack=True).rename('k')
    ratio = ratio.reset_index().merge(fc[['csyt_id', 'field']].drop_duplicates(), how='left', indicator=True)
    extra = ratio[ratio._merge == 'left_only'].drop(columns='_merge').merge(fc.loc[fc.field == 'tong', ['csyt_id', 'ds', *q]])
    extra[q] = extra[q].mul(extra.pop('k'), axis=0)
    out = pd.concat([fc[['csyt_id', 'field', 'ds', *q]], extra, mean4(small, cutoff, cfg['features']['horizon'])],
                    ignore_index=True)
    out['ma_tinh'] = out.csyt_id.map(static.ma_tinh.combine_first(small.groupby('csyt_id').ma_tinh.first()))
    out = out[['ma_tinh', 'csyt_id', 'field', 'ds', *q]].sort_values(['csyt_id', 'field', 'ds'], ignore_index=True)
    missing = set(static.index) - set(out.csyt_id)
    if missing:  # CSYT ngừng gửi số: fold bỏ chuỗi, 28 ngày cuối cũng không có lượt khám
        logging.info(f'{len(missing)} CSYT của model không có lượt khám trong 28 ngày tới gốc: {sorted(missing)[:20]}')
    out.attrs.update(cutoff=cutoff, rows=rows, model=man)
    return out


def mean4(recent, cutoff, horizon):
    """Dự báo CSYT ngoài model: q50 = trung bình 4 ngày cùng thứ trong 28 ngày tới gốc (ngày không có dòng = 0), q10/q90 =
    min/max của 4 ngày đó. recent: dòng (csyt_id, ds, 20 chỉ tiêu) của 28 ngày đó.
    shortcut: không tính lễ, Tết; đủ cho CSYT nhỏ, đổi sang model nếu nhóm này cần chính xác hơn."""
    days = pd.date_range(cutoff - pd.Timedelta(days=27), cutoff, name='ds')
    grid = pd.MultiIndex.from_product([recent.csyt_id.unique(), days], names=['csyt_id', 'ds'])
    y = (recent.set_index(['csyt_id', 'ds'])[PREDICT_FIELDS].reindex(grid, fill_value=0).rename_axis(columns='field')
         .stack(future_stack=True).rename('y').reset_index())
    g = y.groupby(['csyt_id', 'field', y.ds.dt.dayofweek.rename('dow')]).y
    q = pd.concat({'q10': g.min(), 'q50': g.mean(), 'q90': g.max()}, axis=1).reset_index()
    fut = pd.DataFrame({'ds': pd.date_range(cutoff + pd.Timedelta(days=1), periods=horizon)})
    return q.merge(fut.assign(dow=fut.ds.dt.dayofweek), on='dow').drop(columns='dow')


def province(fc):
    """Dự báo cấp tỉnh = tổng dự báo các CSYT trong tỉnh: chuỗi cấp tỉnh của code cũ (SQL data_view DTV_DASH_NGAY_* trong
    DB UserManagement) là tổng theo CSYT của cùng bảng hoc.dtm_hoc_kcb_theo_ngay.
    shortcut: q10/q90 tỉnh = tổng q10/q90 các CSYT (coi sai số các CSYT cùng chiều) nên khoảng rộng hơn thực tế; hiệu
    chỉnh bằng backtest cấp tỉnh nếu cần."""
    return fc.groupby(['ma_tinh', 'field', 'ds'])[['q10', 'q50', 'q90']].sum().reset_index()


def a91(snap, province_of, months=12):
    """Số ca A90/A91 (sốt xuất huyết) theo tỉnh và tháng, thay predict_a91.py + ETS của code cũ (SQL cũ lấy tháng
    2023–2024 nhưng lọc số năm 2025 nên luôn ra 0). Dự báo tháng m = trung bình cùng tháng của 3 năm trước, từ tháng của
    snapshot (chưa đủ số nên không dùng làm lịch sử) tới months − 1 tháng sau. Tỉnh = tỉnh hiện tại của CSYT
    (province_of: csyt_id → ma_tinh); CSYT không còn trong province_of giữ mã tỉnh của dòng.
    shortcut: trung bình mùa, không xu hướng; đổi sang model nếu cần dự báo dịch sát hơn."""
    if not (snap / 'a91.parquet').exists():  # snapshot trích trước 03/12/2026
        return pd.DataFrame({'ma_tinh': [], 'ds': pd.to_datetime([]), 'yhat': []})
    a = pd.read_parquet(snap / 'a91.parquet')
    a['ma_tinh'] = a.csyt_id.map(province_of).fillna(a.ma_tinh)
    a['n'] = a.ym // 100 * 12 + a.ym % 100 - 1  # số tháng tính từ năm 0: tháng trước = n − 1
    day = pd.Timestamp(snap.name)
    cur = day.year * 12 + day.month - 1
    w = (a.pivot_table(index='ma_tinh', columns='n', values='so_luong', aggfunc='sum')
         .reindex(index=sorted(set(province_of) | set(a.ma_tinh)), columns=range(cur - 36, cur)).fillna(0))
    out = pd.DataFrame({pd.Timestamp(year=n // 12, month=n % 12 + 1, day=1): w[[n - 12, n - 24, n - 36]].mean(axis=1)
                        for n in range(cur, cur + months)})
    return out.rename_axis(index='ma_tinh', columns='ds').stack().rename('yhat').round(2).reset_index()


def wide(fc):
    """Một dòng mỗi (ma_tinh, csyt_id, time_id), 20 cột q50: đúng dạng bảng dự báo của code cũ."""
    w = fc.pivot_table(index=['ma_tinh', 'csyt_id', 'ds'], columns='field', values='q50').reindex(
        columns=PREDICT_FIELDS, fill_value=0).fillna(0).round(2).reset_index()
    w.insert(2, 'time_id', w.pop('ds').dt.strftime('%Y%m%d').astype(int))
    return w.rename_axis(columns=None)


def write_db(fc):
    """Ghi dự báo vào hoc.dtm_hoc_kcb_theo_ngay_predict như save_predict_to_datamart (read_pg.py:354–397): xóa rồi chèn
    theo (ma_tinh, csyt_id, time_id), một giao dịch cho cả lô. Chỉ chạy khi biến môi trường WRITE_DB=1 (plan §0: bật
    sau khi người dùng duyệt); mặc định không ghi gì. Trả về số dòng đã ghi."""
    if os.environ.get('WRITE_DB') != '1':
        logging.info('WRITE_DB tắt: không ghi DB')
        return 0
    w = wide(fc)
    cols = ', '.join(w.columns)
    buf = io.StringIO(w.to_csv(index=False, header=False))  # dựng xong dữ liệu rồi mới mở kết nối
    t = time.perf_counter()
    with closing(extract.connect_rw()) as conn, conn, conn.cursor() as cur:
        # Nạp vào bảng tạm bằng COPY, xong mới khóa và đổi dữ liệu bằng 2 câu lệnh: giữ kết nối và khóa vài giây
        cur.execute(f'CREATE TEMP TABLE new_predict ON COMMIT DROP AS SELECT {cols} FROM {TABLE} WITH NO DATA')
        cur.copy_expert('COPY new_predict FROM STDIN WITH (FORMAT csv)', buf)
        cur.execute('ANALYZE new_predict')
        # Bảng không có khóa duy nhất (ma_tinh, csyt_id, time_id): hai lần ghi chồng nhau (API, CronJob, nhiều pod) để
        # lại dòng trùng. Khóa theo tên này bắt chúng ghi lần lượt, tự nhả khi commit/rollback.
        cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))', (TABLE,))
        cur.execute(f'DELETE FROM {TABLE} t USING new_predict v '
                    'WHERE t.ma_tinh = v.ma_tinh AND t.csyt_id = v.csyt_id AND t.time_id = v.time_id')
        cur.execute(f'INSERT INTO {TABLE} ({cols}) SELECT {cols} FROM new_predict')
    logging.info(f'Đã ghi {len(w):,} dòng vào {TABLE}. [perf] giữ kết nối {time.perf_counter() - t:.1f} s')
    return len(w)
