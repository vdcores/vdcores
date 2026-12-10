"""Immutable physical output-weight ranges for the SM90 rotary prefetch variant."""
import ctypes
import torch


class Ranges(ctypes.Structure):
    _fields_ = [("base",ctypes.c_void_p*6),("bytes",ctypes.c_uint32*6)]


def from_weight(weight, percent):
    if not 1 <= percent <= 100:
        raise ValueError("Expected a prefetch percentage in 1..100")
    if torch.is_tensor(weight):
        planes = [weight]
    elif hasattr(weight,"compact_k"):
        planes = [weight.low,weight.codes,weight.dense,weight.compact_k,weight.dense_k,weight.spans]
    elif hasattr(weight,"packets"):
        planes = [weight.packets,weight.fallback]
    else:
        planes = [weight.low,weight.codes,weight.fallback]
        if weight.mode==0:
            planes.append(weight.exceptions)
    arg = Ranges()
    for i,tensor in enumerate(planes):
        if not tensor.is_contiguous() or tensor.data_ptr()%16 or tensor.nbytes>=2**32:
            raise ValueError("Bulk prefetch needs contiguous 16-byte-aligned ranges below 4 GiB")
        arg.base[i] = tensor.data_ptr()
        arg.bytes[i] = (tensor.nbytes * percent // 100) // 16 * 16
    return arg
