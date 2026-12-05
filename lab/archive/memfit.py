"""Can this PC really give an engine the memory the tier simulation assumes?

Commits and locks RAM_GB of RAM and fills VRAM_GB on the GPU at the same time, holds both,
and reports what Windows did: whether the lock was granted, whether the locked RAM is
still resident after the hold, and whether the GPU memory stayed in dedicated VRAM or
spilled into shared memory.

    python lab/archive/memfit.py [RAM_GB=20] [VRAM_GB=13.2]      (the ROCm Python: it needs the GPU)

13.2 GB of VRAM is 11.5 GB of experts plus the 1.7 GB of fixed weights of gpt-oss-120b.
"""
import ctypes
import os
import subprocess
import sys
import time

import numpy as np
import torch

HOLD_S = 15


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
        (name, ctypes.c_uint64) for name in ("total", "avail", "total_page", "avail_page", "total_virtual", "avail_virtual", "avail_ext")
    ]


k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.GetCurrentProcess.restype = ctypes.c_void_p
k32.SetProcessWorkingSetSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
k32.VirtualLock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]


def ram_available():
    m = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
    assert k32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.avail / 1e9


def gpu_usage():
    """(dedicated GB, shared GB) of this process, from the Windows performance counters."""
    path = f"\\GPU Process Memory(pid_{os.getpid()}_*)\\"
    command = f"(Get-Counter '{path}Dedicated Usage','{path}Shared Usage').CounterSamples | ForEach-Object {{ $_.Path.Split('\\')[-1] + '=' + $_.CookedValue }}"
    out = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True).stdout
    total = {"dedicated usage": 0.0, "shared usage": 0.0}
    for line in out.splitlines():
        kind, _, value = line.strip().lower().partition("=")
        if kind in total:
            total[kind] += float(value.replace(",", "."))
    return total["dedicated usage"] / 1e9, total["shared usage"] / 1e9


def main(ram_gb=20, vram_gb=13.2):
    ram_gb, vram_gb = float(ram_gb), float(vram_gb)
    print(f"before: {ram_available():.1f} GB of RAM available")
    n = int(ram_gb * 1e9)
    buf = np.empty(n, dtype=np.uint8)
    buf[:] = 1  # writing commits the pages
    grown = k32.SetProcessWorkingSetSize(k32.GetCurrentProcess(), n + 2**30, n + 2**31)
    locked = k32.VirtualLock(buf.ctypes.data, n)
    print(f"RAM: {ram_gb:.1f} GB committed; working set raised: {bool(grown)}; lock granted: {bool(locked)}"
          + ("" if locked else f" (Windows error {ctypes.get_last_error()})"))

    gb = int(1e9)
    blocks = [torch.ones(min(gb, int(vram_gb * 1e9) - i * gb), dtype=torch.uint8, device="cuda") for i in range(int(np.ceil(vram_gb)))]
    torch.cuda.synchronize()
    dedicated, shared = gpu_usage()
    print(f"VRAM: {sum(b.numel() for b in blocks) / 1e9:.1f} GB filled; this process holds {dedicated:.2f} GB dedicated, {shared:.2f} GB shared")

    time.sleep(HOLD_S)
    t = time.time()
    touched = int(buf[::4096].sum())  # one byte per page: slow only if pages were paged out
    page_s = time.time() - t
    t = time.time()
    on_gpu = sum(int(b[:: 2**20].sum()) for b in blocks)
    torch.cuda.synchronize()
    dedicated, shared = gpu_usage()
    print(f"after {HOLD_S} s: {ram_available():.1f} GB of RAM available; touching every locked page took {page_s:.2f} s ({touched} pages)")
    print(f"after {HOLD_S} s: {dedicated:.2f} GB dedicated, {shared:.2f} GB shared; reading the GPU blocks took {time.time() - t:.2f} s ({on_gpu} samples)")
    print("verdict:", "fits" if locked and shared < 0.3 and ram_available() > 1 else "does NOT fit as assumed")


if __name__ == "__main__":
    main(*sys.argv[1:])
