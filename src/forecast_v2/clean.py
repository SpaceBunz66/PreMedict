"""P1: làm sạch chuỗi ngày theo CSYT (plan §P1, "Làm sạch")."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pandas.api.indexers import BaseIndexer

from forecast_v2.calendar_vn import days_off, in_tet_window

# Chỉ tiêu v1 (plan §P1): 5 model trực tiếp + 5 suy ra từ tong.
FIELDS = ['tong', 'luot_kham', 'ngoai_tru', 'noi_tru', 'cap_cuu', 'bhyt', 'luot_vao', 'luot_ra', 'dung_tuyen', 'trai_tuyen']
KEYS = ('ma_tinh', 'csyt_id', 'ds')


def _daily_files(snapshot_dir, since):
    """(file daily_*.parquet, bộ lọc ngày pyarrow) của snapshot, chung cho load_raw và days_with_rows."""
    files = sorted(snapshot_dir.glob('daily_*.parquet'))
    if not files:
        raise FileNotFoundError(f'Không có daily_*.parquet trong {snapshot_dir}: chạy extract trước')
    # Trước 2021 (DB prod) chỉ có dòng rải rác của 10 CSYT tỉnh 40 (285 lượt), lịch nghỉ calendar/ cũng bắt đầu từ 2021.
    keep = [('time_id', '>=', max(20210101, int(f'{pd.Timestamp(since):%Y%m%d}') if since else 0))]
    # Snapshot tên YYYY-MM-DD = ngày extract: ngày đó còn đang nạp (DB prod), sau đó chỉ có dòng 0 đệm hoặc ngày ra sai.
    extracted = pd.to_datetime(snapshot_dir.name, format='%Y-%m-%d', errors='coerce')
    if not pd.isna(extracted):
        keep.append(('time_id', '<', int(f'{extracted:%Y%m%d}')))
    return files, keep


def load_raw(snapshot_dir, fields=FIELDS, since=None, nonzero=False):
    """Dòng thô (ma_tinh, csyt_id, các chỉ tiêu, ds). since: chỉ lấy từ ngày này (production: đỡ RAM).
    Lọc ngày ngay khi đọc parquet và đổi time_id bằng phép tính số: đọc cả snapshot prod qua chuỗi tốn ~4 GB RAM.
    nonzero: bỏ dòng mọi chỉ tiêu đều 0 (DB đệm 0 cho mọi CSYT mỗi ngày: ~78% số dòng). Làm sạch (build_panel) coi
    dòng đó như ngày không có dòng nên kết quả không đổi; không dùng cho prophet_prod, quality (đếm cả dòng 0)."""
    files, keep = _daily_files(snapshot_dir, since)
    if nonzero:  # lọc trong pyarrow (OR của từng chỉ tiêu ≠ 0): dòng 0 không bị đổi sang pandas
        keep = [keep + [(f, '!=', 0)] for f in fields]
    raw = pd.concat([pd.read_parquet(f, columns=['ma_tinh', 'csyt_id', 'time_id', *fields], filters=keep) for f in files],
                    ignore_index=True)
    t = raw.pop('time_id')
    raw['ds'] = pd.to_datetime(pd.DataFrame({'year': t // 10000, 'month': t // 100 % 100, 'day': t % 100}))
    return raw


def days_with_rows(snapshot_dir, until, since=None):
    """Số ngày có dòng (kể cả dòng toàn 0) của mỗi CSYT tới until, như merge_provinces(load_raw(...)) rồi đếm theo
    csyt_id. Đếm trong pyarrow: load_raw đổi ~6 triệu mã CSYT, mã tỉnh sang chuỗi Python (+0,5 GB RAM ở production)."""
    files, keep = _daily_files(snapshot_dir, since)
    keep = keep + [('time_id', '<=', int(f'{pd.Timestamp(until):%Y%m%d}'))]
    t = pa.concat_tables([pq.read_table(f, columns=['csyt_id', 'time_id'], filters=keep) for f in files],
                         promote_options='permissive')  # như pd.concat của load_raw: file khác kiểu cột vẫn ghép
    n = t.filter(pc.is_valid(t['csyt_id'])).group_by('csyt_id').aggregate([('time_id', 'count_distinct')]).to_pandas()
    return n.set_index('csyt_id').time_id_count_distinct.rename('rows')


def merge_provinces(raw):
    """Cộng dồn một CSYT qua các ma_tinh: sáp nhập tỉnh 07/2025 chia bản ghi giữa mã cũ và mã mới.

    Trả về (daily, province); province[csyt_id] = ma_tinh của bản ghi có tong > 0 mới nhất, cũng là cột ma_tinh
    của daily (etl_holes cần tỉnh của mọi CSYT).
    """
    fields = [c for c in raw.columns if c not in KEYS]
    daily = raw.groupby(['csyt_id', 'ds'], as_index=False)[fields].sum()
    province = raw[raw.tong > 0].sort_values('ds').groupby('csyt_id').ma_tinh.last()
    daily['ma_tinh'] = daily.csyt_id.map(province)
    return daily, province


def reporting_share(daily):
    """Theo ngày: số CSYT báo cáo (tong > 0) / median cùng thứ của 4 tuần trước (NaN khi chưa có tham chiếu).

    So theo cùng thứ để Chủ nhật không bị coi là dừng. Chỉ dùng quá khứ nên không nhìn thấy tương lai.
    """
    rep = daily[daily.tong > 0].groupby('ds').size()
    rep = rep.reindex(pd.date_range(rep.index.min(), rep.index.max()), fill_value=0)
    typical = pd.concat([rep.shift(7 * k) for k in range(1, 5)], axis=1).median(axis=1)
    return rep / typical.where(typical > 0)


def last_data_day(daily, min_share=0.5):
    """Ngày cuối mà reporting_share >= min_share. Sau ngày đó chỉ còn dòng 0 đệm hoặc tháng nạp dở."""
    share = reporting_share(daily)
    return share.index[share >= min_share].max()


def etl_holes(daily, min_share):
    """Lỗ nạp theo tỉnh: DataFrame (csyt_id, ds) của mọi CSYT trong tỉnh vào ngày số CSYT báo cáo (tong > 0) của tỉnh
    < min_share × max cùng thứ của 8 tuần trước. Chỉ dùng quá khứ. daily: mọi CSYT, có cột ma_tinh (merge_provinces).

    DB prod có lỗ cả tỉnh kéo dài ~4 tuần (07/2026, 28/09–19/10/2026): tham chiếu là max 8 tuần thay vì median 4 tuần
    như reporting_share để chính lỗ không kéo tham chiếu xuống. Ngày nghỉ, Tết vắng là thật: build_panel bỏ qua.
    shortcut: tỉnh của CSYT là mã mới nhất cho cả lịch sử; tách theo mã từng ngày nếu cần lỗ của tỉnh cũ trước 07/2025.
    """
    act = daily[daily.tong > 0]
    rep = act.groupby(['ds', 'ma_tinh']).size().unstack(fill_value=0)
    rep = rep.reindex(pd.date_range(rep.index.min(), rep.index.max()), fill_value=0)
    ref = pd.concat([rep.shift(7 * k) for k in range(1, 9)]).groupby(level=0).max()
    hole = (rep < min_share * ref).astype('float32')
    # T7, CN ít CSYT mở nên số đếm nhiễu (~27% tỉnh × ngày cuối tuần bị gắn nhầm): là lỗ khi T6 trước và T2 sau đều lỗ.
    hole.loc[hole.index.dayofweek >= 5] = np.nan
    hole = ((hole.ffill() == 1) & (hole.bfill() == 1)).rename_axis(index='ds', columns='ma_tinh').stack()
    hole = hole[hole].reset_index()[['ds', 'ma_tinh']]
    csyt = act.groupby('csyt_id').ma_tinh.first().reset_index()
    return hole.merge(csyt, on='ma_tinh')[['csyt_id', 'ds']]


def build_panel(daily, last_day, c, holes):
    """Lịch ngày đầy đủ cho mỗi CSYT, từ ngày đầu có tong > 0 tới last_day, kèm các cột:

    off: ngày nghỉ chính thức; tet: trong cửa sổ Tết; hole: lỗ nạp theo tỉnh (holes từ etl_holes), ngoài ngày nghỉ
    và Tết; ok: mask theo ngày (available_mask), False khi
      - ngày không nghỉ, CSYT thường mở vào thứ đó, nhưng tong = 0 (thiếu số liệu), hoặc
      - hole (số của ngày đó có thể nạp dở, kể cả khi tong > 0), hoặc
      - trong rampup_days ngày đầu CSYT lên hệ thống.
    Số 0 vào ngày nghỉ, hoặc vào thứ CSYT vốn đóng cửa, là 0 thật.
    """
    fields = [f for f in daily.columns if f not in KEYS]
    daily = daily[daily.ds <= last_day]
    first = daily[daily.tong > 0].groupby('csyt_id').ds.min()
    n = ((last_day - first).dt.days + 1).to_numpy()
    offset = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    grid = pd.DataFrame({'csyt_id': np.repeat(first.index.to_numpy(), n),
                         'ds': np.repeat(first.to_numpy(), n) + offset.astype('timedelta64[D]')})
    panel = grid.merge(daily[['csyt_id', 'ds', *fields]], on=['csyt_id', 'ds'], how='left')
    panel[fields] = panel[fields].fillna(0).astype('float32')

    panel['off'] = panel.ds.isin(days_off(range(panel.ds.dt.year.min(), panel.ds.dt.year.max() + 1)))
    panel['tet'] = in_tet_window(panel.ds, c['tet_window'])
    keys = pd.MultiIndex.from_frame(panel[['csyt_id', 'ds']])
    panel['hole'] = keys.isin(pd.MultiIndex.from_frame(holes[['csyt_id', 'ds']])) & ~panel.off & ~panel.tet
    weekday = panel.ds.dt.dayofweek
    # shortcut: tỉ lệ mở cửa theo thứ tính trên cả lịch sử; đổi sang cửa sổ trượt nếu CSYT đổi lịch làm việc nhiều.
    open_share = ((panel.tong > 0).astype('float32').where(~panel.off & ~panel.hole)
                  .groupby([panel.csyt_id, weekday]).transform('mean'))
    missing = (panel.tong == 0) & ~panel.off & (open_share >= c['open_weekday_share'])
    panel['ok'] = ~missing & ~panel.hole & (panel.groupby('csyt_id').cumcount() >= c['rampup_days'])
    return panel


def etl_breaks(panel, fields, drop):
    """(tháng × chỉ tiêu) gãy ETL toàn hệ thống: tỉ lệ chỉ tiêu/tong của tháng < (1 - drop) × median 12 tháng trước.

    Tỉ lệ so với tong nên không bị ảnh hưởng bởi số CSYT tăng dần hay tháng nạp dở. Tham chiếu là các tháng
    trước (không đặt ở giữa) để một đợt gãy kéo dài vài tháng không tự kéo tham chiếu xuống.
    shortcut: phát hiện ở cấp toàn hệ thống; tách theo tỉnh nếu có tỉnh gãy riêng.
    """
    total = panel.groupby(panel.ds.dt.to_period('M'))[['tong', *fields]].sum()
    ratio = total[fields].div(total.tong, axis=0)
    return ratio < (1 - drop) * ratio.rolling(12, min_periods=3).median().shift(1)


class _Within(BaseIndexer):
    """Cửa sổ trượt không vượt ra ngoài nhóm; first, last: vị trí đầu và cuối (không gồm) của nhóm chứa mỗi dòng."""
    def get_window_bounds(self, num_values=0, min_periods=None, center=None, closed=None, step=None):
        end = np.arange(1, num_values + 1) + ((self.window_size - 1) // 2 if center else 0)
        return np.maximum(end - self.window_size, self.first), np.minimum(end, self.last)


def rolling_within(x, codes, window, how, min_periods, center=False):
    """Như x.groupby(codes).rolling(window).<how>() theo thứ tự dòng của x, nhưng gọi Cython một lần cho cả bảng thay vì
    lặp Python từng nhóm (hàng chục nghìn nhóm). codes: số thứ tự nhóm (groupby.ngroup), không có -1."""
    order = np.argsort(codes, kind='stable')
    n = np.bincount(codes)
    last = np.cumsum(n)
    w = _Within(window_size=window, first=np.repeat(last - n, n), last=np.repeat(last, n))
    out = np.empty(len(x))
    out[order] = getattr(pd.Series(x.to_numpy()[order]).rolling(w, min_periods=min_periods, center=center), how)()
    return pd.Series(out, index=x.index)


def outliers(panel, field, z):
    """Ngoại lai: |log1p(y) - median| > z × MAD chuẩn hóa, median/MAD trượt trên 9 tuần cùng thứ quanh ngày đó.

    Chỉ xét ngày ok, không nghỉ, ngoài Tết: số thấp vào ngày nghỉ/Tết là thật.
    """
    x = np.log1p(panel[field]).where(panel.ok & ~panel.off & ~panel.tet)
    codes = panel.groupby(['csyt_id', panel.ds.dt.dayofweek]).ngroup().to_numpy()
    median = lambda s: rolling_within(s, codes, 9, 'median', 5, center=True)
    med = median(x)
    dev = (x - med).abs()
    scale = np.maximum(median(dev) / 0.6745, 0.1)  # sàn 0.1 (≈10%): chuỗi phẳng có MAD = 0
    return dev > z * scale
