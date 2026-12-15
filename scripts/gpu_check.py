"""Check that CUDA works, without NVML. Prints one JSON line.

nvidia-smi can fail with "Driver/library version mismatch" after an automatic
driver update, while CUDA still works. Use this check in that case.
"""

import ctypes
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swift4_abliteration.private_io import safe_emit, safe_exception  # noqa: E402


def main() -> None:
    cuda = ctypes.CDLL("libcuda.so.1")
    out = {"cuInit": cuda.cuInit(0)}
    count, version = ctypes.c_int(), ctypes.c_int()
    cuda.cuDeviceGetCount(ctypes.byref(count))
    cuda.cuDriverGetVersion(ctypes.byref(version))
    out.update(devices=count.value, driver_api=version.value)
    if count.value:
        dev, ctx = ctypes.c_int(), ctypes.c_void_p()
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        cuda.cuDeviceGet(ctypes.byref(dev), 0)
        out["ctx"] = cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)
        cuda.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total))
        out.update(free_mib=free.value >> 20, total_mib=total.value >> 20)
        cuda.cuCtxDestroy_v2(ctx)
    out["ok"] = (
        out["cuInit"] == 0 and count.value > 0 and out["ctx"] == 0 and total.value > 0
    )
    safe_emit(out)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        safe_emit(safe_exception(exc))
        sys.exit(1)
