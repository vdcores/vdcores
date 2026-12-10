"""Per-kernel cluster capability and residency, queried before capture."""

import ctypes


class Unavailable(ValueError):
    pass


def inspect(lib, symbol, ranks):
    fn = getattr(lib, symbol)
    fn.argtypes = [ctypes.POINTER(ctypes.c_int)] * 2
    fn.restype = ctypes.c_int
    maximum, active = ctypes.c_int(), ctypes.c_int()
    rc = fn(ctypes.byref(maximum), ctypes.byref(active))
    if rc or maximum.value < ranks or active.value < 1:
        raise Unavailable(
            f"{symbol}: requested {ranks} CTAs, maximum {maximum.value}, "
            f"active clusters {active.value}, CUDA status {rc}"
        )
    return dict(
        ranks=ranks, max_cluster_ctas=maximum.value, active_clusters=active.value
    )
