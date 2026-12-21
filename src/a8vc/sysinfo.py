"""Lightweight cross-platform process telemetry shared across all editions."""

from __future__ import annotations

import os
import sys


def get_process_rss_mb() -> float:
    """Read current process resident memory (RSS) in MiB across Windows, Linux, and macOS."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            get_mem_info = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None)
            if get_mem_info is None:
                get_mem_info = ctypes.windll.psapi.GetProcessMemoryInfo
            if get_mem_info(handle, ctypes.byref(counters), counters.cb):
                return round(counters.WorkingSetSize / (1024 * 1024), 2)
        except Exception:
            return 0.0

    try:
        with open("/proc/self/statm", encoding="utf-8") as fh:
            fields = fh.read().split()
            rss_pages = int(fields[1])
            page_size = os.sysconf("SC_PAGE_SIZE")
            return round((rss_pages * page_size) / (1024 * 1024), 2)
    except Exception:
        pass

    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS returns bytes; Linux/BSD returns KiB
        divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
        return round(rss / divisor, 2)
    except Exception:
        return 0.0
