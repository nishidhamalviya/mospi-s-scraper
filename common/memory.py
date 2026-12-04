"""Small helpers to observe and give back memory (glibc keeps freed heap pages unless asked)."""

from __future__ import annotations

import ctypes
import gc
import os
import sys
from typing import Optional


def rss_mb() -> Optional[float]:
    """Resident set size of this process in MB (Linux /proc; None elsewhere)."""
    if not sys.platform.startswith("linux"):
        return None

    try:
        with open(f"/proc/{os.getpid()}/statm", "rb") as fh:
            pages = int(fh.read().split()[1])
        page_size = os.sysconf("SC_PAGE_SIZE")
        return round(pages * page_size / 2**20, 1)
    except (OSError, ValueError, AttributeError, IndexError):
        return None


def release_memory() -> None:
    """Collect garbage and, on glibc, return free heap pages to the OS (``malloc_trim``)."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass
