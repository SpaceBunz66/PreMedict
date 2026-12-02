"""Production (plan §8): dự báo bằng model train-final đóng trong image, không train lại; ghi DB như code cũ.

Đầu vào: thư mục model (lgbm_q10/q50/q90.txt, config.yaml, static.csv, interval_factors_lgbm.csv) và một snapshot
vừa extract. Đầu ra: bảng dài (ma_tinh, csyt_id, field, ds, q10, q50, q90) cho đủ 20 chỉ tiêu của hợp đồng
hoc.dtm_hoc_kcb_theo_ngay_predict (extract.PREDICT_FIELDS).
"""
import json
import logging
import os
from contextlib import closing

import numpy as np
import pandas as pd
import psycopg2
import yaml
from psycopg2.extras import execute_values

from forecast_v2 import calendar_vn, clean, extract, features, metrics
from forecast_v2.extract import PREDICT_FIELDS
from forecast_v2.models import lgbm

TABLE = 'hoc.dtm_hoc_kcb_theo_ngay_predict'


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


def forecast(model_dir, snap, since=None, min_share=0.85):
    """Dự báo horizon ngày sau gốc cho mọi CSYT trong static.csv. Chỉ tiêu model không dự báo (15/20 chỉ tiêu, hoặc
    chỉ tiêu quá nhỏ ở CSYT đó) = dự báo tong × tỉ lệ chỉ tiêu/tong của 28 ngày tới gốc.
    since: chỉ đọc dữ liệu từ ngày này (production: 2 năm, đủ cho mask và feature 365 ngày; RAM ~6 → ~2 GB).

    shortcut: tỉ lệ cố định 28 ngày, không theo thứ hay mùa; đủ cho chỉ tiêu nhỏ, đổi sang model riêng nếu frontend cần.
    """
    cfg, static, man = load_model(model_dir)
    use = static[[f'use_{f}' for f in cfg['fields']['direct']]]
    daily, _ = clean.merge_provinces(clean.load_raw(snap, since=since))
    cutoff = cutoff_day(daily, min_share)
    if cutoff < pd.Timestamp.today().normalize() - pd.Timedelta(days=7):  # bình thường DB trễ ~2–4 ngày
        # Giữ gốc cũ (dự báo từ ngày chỉ 9–46% CSYT có số như 28/09–16/10/2026 còn tệ hơn) nhưng phải báo ra log
        logging.warning(f'Gốc dự báo {cutoff:%d/%m/%Y} cũ hơn 7 ngày: DB đang nạp thiếu, phần đầu dự báo là ngày đã qua')
    long, st, _ = features.table(daily, use, static, None, None, cfg)
    # Feature tại gốc chỉ cần 450 ngày (rolling 365, cùng kỳ năm trước ≤ 384 ngày quanh Tết); mọi CSYT: RAM 5,4 → 4,2 GB
    long = long[long.ds > cutoff - pd.Timedelta(days=450)]
    df, fs = features.fold(long, st, daily, cutoff, cfg)
    fc = lgbm.predict(model_dir, df, fs, cutoff, cfg)
    fc = metrics.calibrate(fc.assign(model='lgbm', h=(fc.ds - cutoff).dt.days),
                           pd.read_csv(model_dir / 'interval_factors_lgbm.csv', index_col=[0, 1]))
    fc[['csyt_id', 'field']] = fc.unique_id.str.split('|', expand=True)
    q = ['q10', 'q50', 'q90']

    recent, _ = clean.merge_provinces(clean.load_raw(snap, PREDICT_FIELDS, since=cutoff - pd.Timedelta(days=27)))
    recent = recent[(recent.ds <= cutoff) & recent.csyt_id.isin(fc.csyt_id)]
    s = recent.groupby('csyt_id')[PREDICT_FIELDS].sum()
    ratio = s.div(s.tong, axis=0).where(s.tong > 0).fillna(0).rename_axis(columns='field')
    ratio = ratio.stack(future_stack=True).rename('k')
    ratio = ratio.reset_index().merge(fc[['csyt_id', 'field']].drop_duplicates(), how='left', indicator=True)
    extra = ratio[ratio._merge == 'left_only'].drop(columns='_merge').merge(fc.loc[fc.field == 'tong', ['csyt_id', 'ds', *q]])
    extra[q] = extra[q].mul(extra.pop('k'), axis=0)
    out = pd.concat([fc[['csyt_id', 'field', 'ds', *q]], extra], ignore_index=True)
    out['ma_tinh'] = out.csyt_id.map(static.ma_tinh)
    out = out[['ma_tinh', 'csyt_id', 'field', 'ds', *q]].sort_values(['csyt_id', 'field', 'ds'], ignore_index=True)
    missing = set(static.index) - set(out.csyt_id)
    if missing:  # vd. CSYT ngừng gửi số: fold bỏ chuỗi không còn ngày dùng được
        logging.warning(f'{len(missing)} CSYT không dự báo được (không có số gần đây): {sorted(missing)[:20]}')
    # rows: số ngày có số tới gốc (train_info.rows của API cũ); model: manifest của model đang chạy
    out.attrs.update(cutoff=cutoff, rows=daily[daily.ds <= cutoff].groupby('csyt_id').size().to_dict(), model=man)
    return out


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
    rows = list(w.astype(object).itertuples(index=False, name=None))  # object: int/float Python, psycopg2 không nhận numpy.int64
    extract.load_env()
    with closing(psycopg2.connect(host=os.environ['DB_HOST'], port=int(os.environ['DB_PORT']),
                                  dbname=os.environ['DB_NAME'], user=os.environ['DB_USER'],
                                  password=os.environ['DB_PASSWORD'])) as conn, conn, conn.cursor() as cur:
        # Bảng không có khóa duy nhất (ma_tinh, csyt_id, time_id): hai lần ghi chồng nhau (API, CronJob, nhiều pod) để
        # lại dòng trùng. Khóa theo tên này bắt chúng ghi lần lượt, tự nhả khi commit/rollback.
        cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))', (TABLE,))
        execute_values(cur, f'DELETE FROM {TABLE} t USING (VALUES %s) AS v(ma_tinh, csyt_id, time_id) '
                            'WHERE t.ma_tinh = v.ma_tinh AND t.csyt_id = v.csyt_id AND t.time_id = v.time_id',
                       [r[:3] for r in rows])
        execute_values(cur, f'INSERT INTO {TABLE} ({", ".join(w.columns)}) VALUES %s', rows)
    logging.info(f'Đã ghi {len(rows):,} dòng vào {TABLE}')
    return len(rows)
