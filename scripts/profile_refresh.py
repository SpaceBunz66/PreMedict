"""Đo bước làm mới hằng ngày của API (api._refresh) theo từng bước (docs/plan_hieu_nang.md P0). Trong forecast_v2/:

  python scripts/profile_refresh.py --snapshot 2026-12-01 [--save F] [--cprofile 30] [--threads N]
      dự báo từ snapshot có sẵn trong data/ (không đọc DB)
  python scripts/profile_refresh.py --extract [--save F]
      đọc DB như pod (chỉ đọc, từ năm hiện tại − 2) vào runs/perf/<ngày>/ rồi dự báo; không ghi vào data/
      (snapshot thiếu năm ở data/ sẽ bị lệnh train chọn nhầm là snapshot mới nhất)

--save F: ghi dự báo dạng dài ra F (đầu vào của scripts/bench_api.py). --cprofile N: N hàm tốn nhiều thời gian nhất.
--threads N: số luồng OpenMP của LightGBM (giả lập pod ít CPU; pandas vốn chạy một luồng). Không ghi DB.
"""
import argparse
import os
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding='utf-8')  # console Windows mặc định cp1252: lỗi khi in tiếng Việt (cả --help)
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
g = p.add_mutually_exclusive_group(required=True)
g.add_argument('--snapshot', help='tên snapshot trong data/ hoặc đường dẫn tuyệt đối (vd. runs/perf/<ngày> của --extract)')
g.add_argument('--extract', action='store_true')
p.add_argument('--save')
p.add_argument('--cprofile', type=int, default=0)
p.add_argument('--threads', type=int)
args = p.parse_args()
if args.threads:
    os.environ['OMP_NUM_THREADS'] = str(args.threads)  # trước khi import lightgbm

import functools  # noqa: E402
import pandas as pd  # noqa: E402

from forecast_v2 import clean, extract, features, metrics, production  # noqa: E402
from forecast_v2.models import lgbm  # noqa: E402
from forecast_v2.perf import peak_rss_gb  # noqa: E402

rows = []


def timed(mod, name, label):
    f = getattr(mod, name)

    @functools.wraps(f)
    def wrap(*a, **k):
        t = time.perf_counter()
        r = f(*a, **k)
        rows.append((label, time.perf_counter() - t, peak_rss_gb()))
        return r
    setattr(mod, name, wrap)


class Stamped:
    """Thêm số giây đã chạy vào đầu mỗi dòng print của extract.run (mỗi năm một dòng)."""
    def __init__(self, out, t0):
        self.out, self.t0 = out, t0

    def write(self, s):
        self.out.write(''.join(f'  [{time.perf_counter() - self.t0:6.1f} s] {line}' if line.strip() else line
                               for line in s.splitlines(keepends=True)))

    def flush(self):
        self.out.flush()


t_all = time.perf_counter()
if args.extract:
    out = ROOT / 'runs' / 'perf' / date.today().isoformat()  # tên = ngày: production.a91 đọc ngày từ tên thư mục
    print(f'Đọc DB từ năm {date.today().year - 2} vào {out} (như api._refresh):')
    t = time.perf_counter()
    sys.stdout = Stamped(sys.__stdout__, t)
    try:
        snap = extract.run(str(out), since=date.today().year - 2)
    finally:
        sys.stdout = sys.__stdout__
    rows.append(('đọc DB (extract.run)', time.perf_counter() - t, peak_rss_gb()))
    print(f'  dung lượng snapshot: {sum(f.stat().st_size for f in snap.iterdir()) / 2**20:.0f} MB')
else:
    snap = ROOT / 'data' / args.snapshot

for mod, name, label in [(clean, 'load_raw', 'đọc parquet (load_raw)'), (clean, 'merge_provinces', 'gộp tỉnh'),
                         (production, 'cutoff_day', 'chọn gốc (cutoff_day)'), (features, 'table', 'features.table'),
                         (features, 'fold', 'features.fold'), (lgbm, 'design', 'lgbm: dựng ma trận (design)'),
                         (lgbm, '_quantiles', 'lgbm: 3 booster predict'), (metrics, 'calibrate', 'hiệu chỉnh khoảng'),
                         (production, 'mean4', 'CSYT nhỏ (mean4)')]:
    timed(mod, name, label)

t = time.perf_counter()
since = pd.Timestamp.today() - pd.Timedelta(days=730)
if args.cprofile:
    import cProfile
    import pstats
    prof = cProfile.Profile()
    fc = prof.runcall(production.forecast, ROOT / 'model', snap, since=since)
else:
    fc = production.forecast(ROOT / 'model', snap, since=since)
t_fc = time.perf_counter() - t
t = time.perf_counter()
pv = production.province(fc)
province_of = fc.drop_duplicates('csyt_id').set_index('csyt_id').ma_tinh
production.a91(snap, province_of)
rows.append(('cấp tỉnh + A91', time.perf_counter() - t, peak_rss_gb()))

print(f'\nGốc {fc.attrs["cutoff"]:%d/%m/%Y}, {fc.csyt_id.nunique()} CSYT, {len(fc):,} dòng dự báo'
      + (f', OMP_NUM_THREADS={args.threads}' if args.threads else ''))
print(f'{"bước":32s} {"giây":>7s}  RAM đỉnh tới hết bước')
for label, s, gb in rows:
    print(f'{label:32s} {s:7.1f}  {gb:5.2f} GB')
inner = sum(s for label, s, _ in rows if label not in ('đọc DB (extract.run)', 'cấp tỉnh + A91'))
print(f'{"(còn lại trong forecast)":32s} {t_fc - inner:7.1f}')
print(f'{"TỔNG":32s} {time.perf_counter() - t_all:7.1f}' + ('  (cProfile làm chậm, chỉ so tỉ lệ)' if args.cprofile else ''))
if args.cprofile:
    print(f'\ncProfile: {args.cprofile} hàm có cumtime lớn nhất trong forecast_v2, rồi tottime lớn nhất toàn bộ')
    st = pstats.Stats(prof, stream=sys.stdout)
    st.sort_stats('cumulative').print_stats(r'forecast_v2', args.cprofile)
    st.sort_stats('tottime').print_stats(args.cprofile)
if args.save:
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    fc.to_csv(args.save, index=False, date_format='%Y-%m-%d')
    print(f'Đã ghi {args.save}')
