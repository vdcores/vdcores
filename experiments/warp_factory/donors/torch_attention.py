"""Production BF16 grouped-query decode via one explicitly selected PyTorch SDPA backend."""
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


BACKENDS = {"torch-flash": SDPBackend.FLASH_ATTENTION, "torch-cudnn": SDPBackend.CUDNN_ATTENTION}


class TorchDecodeAttention:
    """Consume Q plus the complete contiguous KV cache. The caller appends the current token."""
    def __init__(self, batch, seq, mode, device):
        if mode not in BACKENDS or not 1 <= batch <= 8 or seq < 1:
            raise ValueError("Invalid installed SDPA decode configuration")
        self.batch, self.seq, self.backend = batch, seq, BACKENDS[mode]
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Expected a CUDA device")
        if self.device.index is None:
            self.device = torch.device("cuda",torch.cuda.current_device())

    def run(self, q, k, v, _out=None):
        if (q.shape not in ((self.batch,4096),(self.batch,32,128)) or
                k.shape != (self.batch,8,self.seq,128) or v.shape != k.shape):
            raise ValueError("Unexpected decode Q/K/V dimensions")
        for t in (q,k,v):
            if t.dtype!=torch.bfloat16 or t.device!=self.device or not t.is_contiguous():
                raise ValueError("Expected contiguous BF16 Q/K/V on the plan device")
        query = q.view(self.batch,32,1,128)
        with sdpa_kernel(self.backend):
            # All cached positions are visible to this one decode query.
            # PyTorch's is_causal=True would use a top-left aligned triangular mask.
            result = torch.nn.functional.scaled_dot_product_attention(
                query,k,v,dropout_p=0.0,is_causal=False,enable_gqa=True)
        return result.view(self.batch,4096)
