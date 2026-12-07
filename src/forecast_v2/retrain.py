"""Train lại hằng tháng: python -m forecast_v2.cli retrain (CronJob k8s/retrain.yaml, 02:00 ngày 1). README mục 10.

1. Đọc DB, chọn CSYT, dựng feature như train tay (README mục 4), bằng config của model đang dùng.
2. Thi thử: giấu tối đa 30 ngày cuối, train model mới trên phần còn lại, chấm cùng model đang dùng trên đúng các ngày đó.
3. Model mới không kém thì train trên toàn bộ dữ liệu, dự báo thử như API, rồi đưa vào MODEL_STORE. API dùng model đó
   từ lần làm mới kế tiếp (production.model_dir).
Không đạt bước nào thì dừng với lỗi và model đang dùng giữ nguyên. Không ghi DB. Không có MODEL_STORE (máy dev): model mới
chỉ nằm trong artifacts/lgbm/.
"""
import json
import os
import shutil
from pathlib import Path

import pandas as pd

from forecast_v2 import backtest, extract, facilities, features, production, quality
from forecast_v2.models import lgbm
from forecast_v2.perf import peak_rss_gb

MIN_DAYS = 14      # thi thử cần ít nhất chừng này ngày số thật mà model đang dùng chưa học
MIN_CSYT = 0.8     # tập train co lại quá 20% so với model đang dùng: DB đang nạp thiếu, không train
TOLERANCE = 1.02   # WAPE model mới được cao hơn tối đa 2%: chênh lệch nhỏ là nhiễu, dữ liệu mới hơn vẫn có lợi


def compare(base, man, snap, cfg):
    """WAPE của model đang dùng và của model train lại, trên các ngày sau cutoff mà cả hai đều chưa học."""
    st, long, daily = backtest.load(snap, cfg)
    n = st.csyt_id.nunique()
    if n < MIN_CSYT * man['csyt']:
        raise RuntimeError(f'Chỉ {n} CSYT đạt chuẩn để train (model đang dùng: {man["csyt"]}): kiểm tra DB có nạp thiếu không')
    last = long.ds[long.y.notna()].max()
    cutoff = max(last - pd.Timedelta(days=cfg['features']['horizon']), pd.Timestamp(man['train_until']))
    if (last - cutoff).days < MIN_DAYS:
        raise RuntimeError(f'Số thật tới {last:%d/%m/%Y}, model đang dùng đã học tới {man["train_until"]}: '
                           f'chưa đủ {MIN_DAYS} ngày mới để thi thử')
    df, fs = features.fold(long, st, daily, cutoff, cfg)
    del long, daily
    y = df.loc[(df.ds > cutoff) & (df.available_mask > 0), ['unique_id', 'ds', 'y']]

    def wape(fc):
        m = y.merge(fc, on=['unique_id', 'ds'])
        return round(float((m.q50 - m.y).abs().sum() / m.y.sum()), 4)

    return {'cutoff': f'{cutoff:%Y-%m-%d}', 'until': f'{last:%Y-%m-%d}', 'points': len(y),
            'wape_current': wape(lgbm.predict(base, df, fs, cutoff, cfg)),
            'wape_new': wape(lgbm.forecast(df, fs, cutoff, cfg))}


def run(snap=None):
    """snap: snapshot có sẵn (đã extract); None: đọc DB. Trả về thư mục model mới."""
    base = production.model_dir()
    cfg, _, man = production.load_model(base)
    print(f'Model đang dùng: {base}, học tới {man["train_until"]}')
    snap = snap or extract.run(since=2021)  # load_raw không dùng số trước 2021
    for step in (quality, facilities, features):
        step.run(snap, cfg)
    result = compare(base, man, snap, cfg)
    print(f'Thi thử: {result}. RAM đỉnh {peak_rss_gb():.1f} GB')
    if not result['wape_new'] <= TOLERANCE * result['wape_current']:  # NaN cũng là không đạt
        raise RuntimeError(f'Model mới kém model đang dùng, không thay: {result}')

    out = backtest.final(snap, cfg, ['lgbm'], base)
    fc = production.forecast(out, snap, since=pd.Timestamp(snap.name) - pd.Timedelta(days=730))  # đúng đường API chạy
    if fc.empty or fc.q50.isna().any():
        raise RuntimeError(f'{out}: dự báo thử bị thiếu, không đưa vào dùng')
    new = json.loads((out / 'manifest.json').read_text(encoding='utf-8')) | {'retrain': result | {'base': str(base)}}
    (out / 'manifest.json').write_text(json.dumps(new, ensure_ascii=False, indent=2), encoding='utf-8')
    if store := os.environ.get('MODEL_STORE'):
        tmp = Path(store) / f'.{out.name}'  # chép xong mới đổi tên: API không bao giờ thấy thư mục chép dở
        shutil.copytree(out, tmp)
        tmp.rename(tmp.with_name(out.name))
        print(f'Đã đưa vào {store}: API dùng từ lần làm mới kế tiếp. RAM đỉnh {peak_rss_gb():.1f} GB')
    else:
        print(f'Không có MODEL_STORE: model mới chỉ ở {out}, chưa đưa vào dùng. RAM đỉnh {peak_rss_gb():.1f} GB')
    return out
