"""Đo độ trễ API (docs/plan_hieu_nang.md P0). Chạy trong forecast_v2/ với PYTHONPATH=src.

  python scripts/bench_api.py inproc --forecast F [--profile] [--refresh SNAPSHOT]
      Gọi thẳng app Flask (không qua mạng), dự báo nạp từ F: thời gian từng endpoint chỉ đọc.
      --profile: cProfile một request /predict/ma_csyt (thời gian nằm ở đâu).
      --refresh: đo lại /predict/ma_csyt trong lúc production.forecast(SNAPSHOT) chạy ở luồng nền như api._refresh.
  python scripts/bench_api.py serve --forecast F [--port 5055]
      Chạy API qua HTTP (werkzeug, nhiều luồng như gunicorn --threads) với dự báo nạp từ F: không đọc DB, không ghi DB.
  python scripts/bench_api.py load --url URL --csyt TINH:CSYT[,TINH:CSYT…] [--concurrency 1,4,16] [--seconds 15]
      Gửi request song song qua HTTP tới URL bất kỳ: máy dev (serve), pod mới hay service Prophet cũ (cùng hợp đồng
      API). Chỉ gọi endpoint chỉ đọc. Với service cũ: mỗi request theo CSYT train lại Prophet (vài giây CPU của pod
      prod), nên để --concurrency 1 và --seconds ngắn.

F: dự báo dạng dài (ma_tinh, csyt_id, field, ds, q10, q50, q90), ghi bằng scripts/profile_refresh.py --save F.
"""
import argparse
import cProfile
import os
import pstats
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ['WRITE_DB'] = '0'  # không bao giờ ghi DB khi đo, kể cả khi shell đang bật


def load_state(path):
    """Nạp dự báo từ file vào api._state như sau một lần làm mới; day = hôm nay nên API không đọc DB, không chạy job AI."""
    from forecast_v2 import api, production
    fc = pd.read_csv(path, dtype={'ma_tinh': str, 'csyt_id': str}, parse_dates=['ds'])
    attrs = {'cutoff': fc.ds.min() - pd.Timedelta(days=1), 'rows': {}, 'model': {}}
    api._state.update(day=date.today(), fc=fc, attrs=attrs, pv=production.province(fc), ai_day=date.today(),
                      a91=pd.DataFrame({'ma_tinh': pd.Series(dtype=str), 'ds': pd.to_datetime([]), 'yhat': []}))
    return api, fc


def cases(fc, ma_tinh, csyt_id):
    """(tên, method, path, body) của các endpoint chỉ đọc, không cần DB."""
    d0, d1 = f'{fc.ds.min():%Y-%m-%d}', f'{fc.ds.max():%Y-%m-%d}'
    return [
        ('/health', 'GET', '/health', None),
        ('/predict/ma_csyt 30 ngày', 'POST', '/predict/ma_csyt', {'ma_tinh': ma_tinh, 'ma_csyt': csyt_id, 'periods': 30}),
        ('/predict/daterange CSYT', 'POST', '/predict/daterange',
         {'province': ma_tinh, 'ma_csyt': csyt_id, 'column': 'tong', 'start_date': d0, 'end_date': d1}),
        ('/predict tỉnh', 'POST', '/predict',
         {'province': ma_tinh, 'data_code': 'DTV_DASH_NGAY_BHYT', 'column': 'tong_hs', 'periods': 30}),
        ('/predict/daterange tỉnh', 'POST', '/predict/daterange',
         {'province': ma_tinh, 'data_code': 'DTV_DASH_NGAY_NOI_NGOAI_TRU', 'column': 'kham_benh',
          'start_date': d0, 'end_date': d1}),
        ('/predict/datamart mọi tỉnh', 'POST', '/predict/datamart', {'target_date': d0}),
    ]


def summary(ts):
    q = statistics.quantiles(ts, n=20, method='inclusive') if len(ts) > 1 else ts * 19  # inclusive: p95 ≤ max
    return f'trung vị {statistics.median(ts):7.1f} ms  p95 {q[18]:7.1f} ms  max {max(ts):7.1f} ms'


def inproc(args):
    import logging
    api, fc = load_state(args.forecast)
    logging.disable(logging.INFO)  # log [perf] mỗi request làm rối kết quả; thời gian log vẫn tính (như pod)
    c = api.app.test_client()
    u = fc.drop_duplicates('csyt_id').iloc[fc.csyt_id.nunique() // 2]  # một CSYT ở giữa danh sách
    print(f'{len(fc):,} dòng dự báo, {fc.csyt_id.nunique()} CSYT; CSYT đo {u.ma_tinh}/{u.csyt_id}')
    for name, method, path, body in cases(fc, u.ma_tinh, u.csyt_id):
        call = lambda: c.open(path, method=method, json=body)
        r = call()
        assert r.status_code == 200 and 'error' not in (r.json or {}), (name, r.status_code, r.json)
        ts = []
        for _ in range(args.n):
            t = time.perf_counter()
            call()
            ts.append((time.perf_counter() - t) * 1000)
        print(f'{name:28s} {summary(ts)}  {len(r.data) / 1024:6.1f} KB')
    body = {'ma_tinh': u.ma_tinh, 'ma_csyt': u.csyt_id, 'periods': 30}
    if args.profile:
        p = cProfile.Profile()
        p.runcall(lambda: [c.post('/predict/ma_csyt', json=body) for _ in range(10)])
        print('\ncProfile 10 request /predict/ma_csyt (cumtime):')
        pstats.Stats(p, stream=sys.stdout).sort_stats('cumulative').print_stats(r'forecast_v2|pandas/core/(ops|frame|reshape)|flask/json', 25)
    if args.refresh:
        from forecast_v2 import production
        call = lambda: c.post('/predict/ma_csyt', json=body)

        def measure(stop):
            ts = []
            while not stop():
                t = time.perf_counter()
                call()
                ts.append((time.perf_counter() - t) * 1000)
                time.sleep(0.2)  # ~5 request/s: tải nhẹ, đo độ trễ chứ không đo thông lượng
            return f'{len(ts)} request, {summary(ts)}'
        t0 = time.time()
        print('\n/predict/ma_csyt không làm mới:', measure(lambda: time.time() - t0 > 15))
        th = threading.Thread(target=production.forecast, args=(ROOT / 'model', ROOT / 'data' / args.refresh),
                              kwargs={'since': pd.Timestamp.today() - pd.Timedelta(days=730)})
        t0 = time.time()
        th.start()
        print('/predict/ma_csyt trong lúc làm mới:', measure(lambda: not th.is_alive()),
              f'(làm mới {time.time() - t0:.0f} s)')


def serve(args):
    import logging
    from werkzeug.serving import run_simple
    api, fc = load_state(args.forecast)
    logging.getLogger('werkzeug').setLevel(logging.WARNING)
    print(f'API trên http://127.0.0.1:{args.port} với {fc.csyt_id.nunique()} CSYT; ví dụ --csyt '
          + ','.join(f'{m}:{c}' for m, c in fc.drop_duplicates('csyt_id')[['ma_tinh', 'csyt_id']].sample(3, random_state=0)
                     .itertuples(index=False)), flush=True)
    run_simple('127.0.0.1', args.port, api.app, threaded=True)


def load(args):
    import requests
    pairs = [p.split(':') for p in args.csyt.split(',')]
    body = {
        'CSYT /predict/ma_csyt': lambda i: ('/predict/ma_csyt', {'ma_tinh': pairs[i % len(pairs)][0],
                                                                 'ma_csyt': pairs[i % len(pairs)][1], 'periods': 30}),
        'tỉnh /predict': lambda i: ('/predict', {'province': pairs[i % len(pairs)][0], 'data_code': 'DTV_DASH_NGAY_BHYT',
                                                 'column': 'tong_hs', 'periods': 30}),
    }
    for name, make in body.items():
        for conc in map(int, args.concurrency.split(',')):
            ts, errors, stop = [], [], time.time() + args.seconds

            def worker(k):
                i, s = k, requests.Session()  # mỗi luồng một Session (giữ kết nối, không chia sẻ giữa luồng)
                while time.time() < stop:
                    path, payload = make(i)
                    t = time.perf_counter()
                    try:
                        r = s.post(args.url.rstrip('/') + path, json=payload, timeout=300)
                        ok = r.status_code == 200 and 'error' not in r.json()
                    except Exception as e:  # đo cả lỗi mạng/timeout, không dừng cả lượt đo
                        ok, r = False, e
                    (ts if ok else errors).append((time.perf_counter() - t) * 1000)
                    if not ok and len(errors) == 1:
                        print(f'  lỗi đầu tiên: {getattr(r, "text", r)!s:.200}')
                    i += conc
            t0 = time.perf_counter()
            with ThreadPoolExecutor(conc) as ex:
                list(ex.map(worker, range(conc)))
            el = time.perf_counter() - t0
            print(f'{name:22s} song song {conc:3d}: {len(ts):5d} ok, {len(errors)} lỗi, {len(ts) / el:6.1f} req/s, '
                  + (summary(ts) if ts else ''))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')  # console Windows mặc định cp1252: lỗi khi in tiếng Việt (cả --help)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    a = sub.add_parser('inproc')
    a.add_argument('--forecast', required=True)
    a.add_argument('--n', type=int, default=30, help='số lần đo mỗi endpoint')
    a.add_argument('--profile', action='store_true')
    a.add_argument('--refresh', help='snapshot trong data/ để chạy làm mới song song')
    a = sub.add_parser('serve')
    a.add_argument('--forecast', required=True)
    a.add_argument('--port', type=int, default=5055)
    a = sub.add_parser('load')
    a.add_argument('--url', required=True)
    a.add_argument('--csyt', required=True, help='TINH:CSYT, nhiều cặp cách nhau dấu phẩy (xoay vòng)')
    a.add_argument('--concurrency', default='1,4,16')
    a.add_argument('--seconds', type=float, default=15)
    args = p.parse_args()
    {'inproc': inproc, 'serve': serve, 'load': load}[args.mode](args)
