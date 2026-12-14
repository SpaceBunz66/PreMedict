"""Cập nhật model hằng tháng bằng refit: python -m forecast_v2.cli retrain (CronJob k8s/retrain.yaml, 02:00 ngày 1).
README mục 10; vì sao refit: docs/cap_nhat_model_hang_thang.md.

Pod giới hạn 2 GB nên không train lại từ đầu (~8 GB): refit 3 model của model đang dùng (giữ cây, chỉnh lá) bằng tối đa
NEW_DAYS ngày số mới nhất; giữ tập CSYT (static.csv), config và hệ số khoảng tin cậy.
1. Đọc DB 2 năm như API; gốc = ngày cuối có số đủ (như production.forecast).
2. Chấm lại tháng vừa qua, từ train_until của model đang dùng tới gốc (tối đa horizon ngày): WAPE q50 của model đang dùng,
   model trong image (train lại từ đầu, không refit) và mean4 trên cùng các điểm. canh_bao khi model đang dùng không hơn
   mean4: ở 8 gốc backtest Prophet cũ chưa lần nào hơn mean4 quá 1%, nên lúc đó model đã tụt về mức Prophet cũ.
3. Refit, dự báo thử như API, đưa vào MODEL_STORE; manifest.json mang lịch sử chấm (lich_su), API trả ở GET /model.
Dừng với lỗi và giữ model đang dùng khi: chưa đủ MIN_DAYS ngày số mới, DB nạp thiếu, dự báo thử bị thiếu. Không ghi DB.
Không có MODEL_STORE (máy dev): model mới chỉ nằm trong artifacts/lgbm/.
"""
import json
import os
import shutil
import time
from datetime import date
from pathlib import Path

import pandas as pd

from forecast_v2 import clean, extract, features, production
from forecast_v2.models import baselines, lgbm
from forecast_v2.perf import peak_rss_gb, release_memory

NEW_DAYS = 30   # RAM tỉ lệ với số mẫu: 30 ngày đỉnh 1,5 GB trong container 2 GB, 60 ngày sẽ vượt
MIN_DAYS = 14   # cần ít nhất chừng này ngày số thật mà model đang dùng chưa học
MIN_CSYT = 0.8  # CSYT tập chặt có số trong các ngày mới dưới 80%: DB đang nạp thiếu, không refit
OUT = extract.ROOT / 'artifacts' / 'lgbm'


def score(y, forecasts):
    """(số điểm, WAPE q50 của từng model) trên cùng các điểm: bỏ điểm mà model nào đó không có dự báo (mean4: CSYT
    chưa có đủ thứ trong tuần)."""
    m = y
    for name, fc in forecasts.items():
        m = m.merge(fc[['unique_id', 'ds', 'q50']].rename(columns={'q50': name}), on=['unique_id', 'ds'])
    m = m.dropna()
    return len(m), {name: round(float((m[name] - m.y).abs().sum() / m.y.sum()), 4) for name in forecasts}


def run(snap=None):
    """snap: snapshot có sẵn (đã extract); None: đọc DB. Trả về thư mục model mới."""
    base = production.model_dir()
    cfg, static, man = production.load_model(base)
    print(f'Model đang dùng: {base}, học tới {man["train_until"]}')
    snap = snap or extract.run(since=date.today().year - 2)  # như API
    since = pd.Timestamp(snap.name) - pd.Timedelta(days=production.SINCE_DAYS)
    daily, _ = clean.merge_provinces(clean.load_raw(snap, since=since, nonzero=True))
    cutoff = production.cutoff_day(daily, production.MIN_SHARE)
    horizon = cfg['features']['horizon']
    start = max(pd.Timestamp(man['train_until']), cutoff - pd.Timedelta(days=horizon))
    if (cutoff - start).days < MIN_DAYS:
        raise RuntimeError(f'Số thật tới {cutoff:%d/%m/%Y}, model đang dùng đã học tới {man["train_until"]}: '
                           f'chưa đủ {MIN_DAYS} ngày mới')
    strict = static[static.strict]
    recent = daily.csyt_id[(daily.ds > start) & (daily.ds <= cutoff)]  # load_raw nonzero: có dòng là có số
    if recent[recent.isin(strict.index)].nunique() < MIN_CSYT * len(strict):
        raise RuntimeError(f'Dưới {MIN_CSYT:.0%} trong {len(strict)} CSYT tập chặt có số sau {start:%d/%m/%Y}: '
                           'kiểm tra DB có nạp thiếu không')
    # Gốc refit xa nhất cách cutoff NEW_DAYS + horizon ngày, gốc chấm lại gần hơn
    long, st, _ = features.table(daily, static[[f'use_{f}' for f in cfg['fields']['direct']]], strict, None, None, cfg,
                                 after=cutoff - pd.Timedelta(days=production.FEATURE_DAYS + NEW_DAYS + horizon))

    df, fs = features.fold(long, st, daily, start, cfg)
    y = df.loc[(df.ds > start) & (df.ds <= cutoff) & (df.available_mask > 0), ['unique_id', 'ds', 'y']]
    models = {'wape_model': lgbm.predict(base, df, fs, start, cfg), 'wape_mean4': baselines.mean4(df, fs, start, cfg)}
    if production.load_model(production.MODEL)[0] == cfg:  # image khác config: feature khác, không chấm chung được
        models['wape_model_image'] = (models['wape_model'] if base == production.MODEL
                                      else lgbm.predict(production.MODEL, df, fs, start, cfg))
    points, wape = score(y, models)
    del df
    if not points:
        raise RuntimeError(f'Không có điểm nào có số thật từ {start:%d/%m/%Y} tới {cutoff:%d/%m/%Y} để chấm')
    wape.setdefault('wape_model_image', None)
    result = {'ngay_chay': f'{date.today()}', 'cham_tu': f'{start + pd.Timedelta(days=1):%Y-%m-%d}',
              'cham_den': f'{cutoff:%Y-%m-%d}', 'diem': points, **wape,
              'canh_bao': wape['wape_model'] >= wape['wape_mean4']}
    print(f'Chấm lại tháng vừa qua: {result}. RAM đỉnh {peak_rss_gb():.2f} GB')
    if result['canh_bao']:
        print('CẢNH BÁO: model không còn hơn mean4 (mức Prophet cũ): nên train lại từ đầu trên máy dev (README mục 10)')

    df, fs = features.fold(long, st, daily, cutoff, cfg)
    del long, daily
    out = OUT / f'{pd.Timestamp.now():%Y%m%d-%H%M%S}'
    out.mkdir(parents=True)
    for name in ('config.yaml', 'static.csv', 'interval_factors_lgbm.csv'):
        shutil.copy(base / name, out)
    new_days = min(NEW_DAYS, (cutoff - pd.Timestamp(man['train_until'])).days)
    t0 = time.perf_counter()
    rows = lgbm.update(base, df, fs, cutoff, cfg, new_days, out)
    del df, fs
    release_memory()  # dự báo thử tốn như một lần làm mới của API: không trả thì đỉnh 1,79 GB
    new = man | {'snapshot': snap.name, 'train_until': f'{cutoff:%Y-%m-%d}', 'train_rows': rows,
                 'seconds': round(time.perf_counter() - t0),
                 'train_lai_tu_dau': man.get('train_lai_tu_dau', man['train_until']),
                 'refit': {'base': base.name, 'new_days': new_days, 'decay': lgbm.REFIT_DECAY},
                 'lich_su': man.get('lich_su', []) + [result]}
    (out / 'manifest.json').write_text(json.dumps(new, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Refit {rows:,} mẫu ({new_days} ngày tới {cutoff:%d/%m/%Y}). RAM đỉnh {peak_rss_gb():.2f} GB')

    fc = production.forecast(out, snap, since=since)  # đúng đường API chạy
    if fc.empty or fc.q50.isna().any():
        raise RuntimeError(f'{out}: dự báo thử bị thiếu, không đưa vào dùng')
    if store := os.environ.get('MODEL_STORE'):
        tmp = Path(store) / f'.{out.name}'  # chép xong mới đổi tên: API không bao giờ thấy thư mục chép dở
        shutil.copytree(out, tmp)
        tmp.rename(tmp.with_name(out.name))
        print(f'Đã đưa vào {store}: API dùng từ lần làm mới kế tiếp. RAM đỉnh {peak_rss_gb():.2f} GB')
    else:
        print(f'Không có MODEL_STORE: model mới chỉ ở {out}, chưa đưa vào dùng. RAM đỉnh {peak_rss_gb():.2f} GB')
    return out
