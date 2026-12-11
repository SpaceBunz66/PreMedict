"""extract.run với DB giả: COPY ra bytes, đọc/ghi parquet từng đoạn (RAM pod 2 GB) mà dữ liệu như đọc cả năm một lần."""
import io

import pandas as pd

from forecast_v2 import extract
from forecast_v2.extract import PREDICT_FIELDS

CSV = ('ma_tinh,csyt_id,time_id,' + ','.join(PREDICT_FIELDS) + '\n'
       '01,00001,20251124,' + ','.join(['12'] * len(PREDICT_FIELDS)) + '\n'
       ',00002,20251124,0.5' + ',0' * (len(PREDICT_FIELDS) - 1) + '\n')  # ma_tinh NULL, số lẻ


class Cur:
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def execute(self, sql, args=None):  # cột trả về: tên sau cùng của từng mục trong SELECT
        self.description = [type('Col', (), {'name': c.split()[-1]})
                            for c in sql.split(' FROM ')[0].removeprefix('SELECT ').split(',')]
    def fetchone(self): return (20251124, 20251124)
    def fetchall(self): return []
    def copy_expert(self, sql, f): f.write(CSV if isinstance(f, io.TextIOBase) else CSV.encode())


class Conn:
    def cursor(self): return Cur()
    def close(self): pass


def test_run_writes_daily_as_reading_whole_year(tmp_path, monkeypatch):
    monkeypatch.setattr(extract, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(extract, 'connect', lambda timeout_ms=None: Conn())
    out = extract.run('2025-11-25')
    dtypes = {'ma_tinh': str, 'csyt_id': str, 'time_id': 'int32'} | {f: 'float32' for f in PREDICT_FIELDS}
    pd.read_csv(io.StringIO(CSV), dtype=dtypes).to_parquet(tmp_path / 'old.parquet', index=False)  # cách cũ
    pd.testing.assert_frame_equal(pd.read_parquet(out / 'daily_2025.parquet'), pd.read_parquet(tmp_path / 'old.parquet'))
