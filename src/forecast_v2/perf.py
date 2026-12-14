"""Đo hiệu năng (docs/plan_hieu_nang.md P0): RAM đỉnh của process, dùng cho log API và scripts/profile_refresh.py."""
import ctypes
import gc
import sys


def peak_rss_gb():
    """RAM đỉnh (GB) của process từ lúc khởi động: Linux (pod) ru_maxrss, Windows (máy dev) PeakWorkingSetSize."""
    if sys.platform != 'win32':
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # Linux: KB

    class Counters(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS
        _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong)] + [
            (n, ctypes.c_size_t) for n in ('PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                                           'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage',
                                           'PagefileUsage', 'PeakPagefileUsage')]
    c = Counters(cb=ctypes.sizeof(Counters))
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    if not k32.K32GetProcessMemoryInfo(ctypes.c_void_p(k32.GetCurrentProcess()), ctypes.byref(c), c.cb):
        raise ctypes.WinError()
    return c.PeakWorkingSetSize / 2**30


def release_memory():
    """Trả bộ nhớ đã giải phóng cho hệ điều hành: glibc giữ lại nên RAM đỉnh tăng dần qua mỗi lượt (pod Linux)."""
    gc.collect()
    if sys.platform == 'linux':
        ctypes.CDLL('libc.so.6').malloc_trim(0)
