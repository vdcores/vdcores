import operator

import torch

from . import runtime
from .tma_utils import build_tma_paged_kv, bytes2slots

class _PagedCacheGeometry:
    """One layer's fixed mappings and uniformly shaped KV pages.

    Each page is contiguous CUDA BF16 [2, request, token, head, dim],
    with separate K and V regions. Page IDs index the supplied page sequence.
    Keep mappings and allocations stable while a schedule executes.
    Payload contents may change through ordered paged stores.
    """

    def __init__(self, *, pages, context_table, kv_seq_len):
        self.pages = tuple(pages)
        if not self.pages:
            raise ValueError("pages must contain at least one physical page")
        first = self.pages[0]
        if not isinstance(first, torch.Tensor) or first.ndim != 5 or first.shape[0] != 2:
            raise ValueError("each page must have shape [2, request, token, head, dim]")
        _, self.num_req, self.tokens_per_page, self.num_kv_heads, self.head_dim = first.shape
        if any(dim <= 0 or dim > 0xFFFFFFFF for dim in first.shape):
            raise ValueError("page dimensions must be positive uint32 values")
        if not (self.head_dim <= 256 and self.num_kv_heads <= 256):
            raise ValueError("head_dim and num_kv_heads must fit TMA box dimensions (<=256)")
        if self.head_dim % 8:
            raise ValueError("head_dim must be a multiple of 8 for 16-byte TMA strides")
        if (self.num_kv_heads * self.head_dim * 2) % 128:
            raise ValueError("each packed K/V tile must be 128-byte aligned in shared memory")
        if not 0 < bytes2slots(self.bytes_per_token()) < runtime.config.num_slots:
            raise ValueError("token payload exceeds normal shared-memory slots")
        self.kv_seq_len = operator.index(kv_seq_len)
        if not 0 < self.kv_seq_len <= 0xFFFFFFFF or self.kv_seq_len % self.tokens_per_page:
            raise ValueError("kv_seq_len must be positive uint32 and divisible by tokens_per_page")
        for page in self.pages:
            if not isinstance(page, torch.Tensor) or tuple(page.shape) != tuple(first.shape):
                raise ValueError("all physical pages must have the same [2,R,S,H,D] shape")
            if not page.is_cuda or page.dtype != torch.bfloat16 or not page.is_contiguous():
                raise ValueError("pages must be contiguous CUDA BF16 tensors")
            if page.device != first.device or page.data_ptr() % 16:
                raise ValueError("pages must share a device and have 16-byte aligned addresses")
        if (not isinstance(context_table, torch.Tensor) or not context_table.is_cuda
                or context_table.dtype != torch.int64 or not context_table.is_contiguous()
                or context_table.device != first.device
                or tuple(context_table.shape) != (self.num_req, self.kv_seq_len // self.tokens_per_page)):
            raise ValueError("context_table must be contiguous CUDA int64 [num_req, kv_seq_len / tokens_per_page] on the page device")
        if context_table.min().item() < 0 or context_table.max().item() >= len(self.pages):
            raise ValueError("context_table entries must name valid mapped physical pages")
        self.context_table = context_table

    def bytes_per_token(self):
        return 2 * self.num_kv_heads * self.head_dim * 2

    def validate_ids(self, token_id, session_id):
        token_id, session_id = operator.index(token_id), operator.index(session_id)
        if not 0 <= token_id < min(self.kv_seq_len, 1 << 16):
            raise ValueError("token_id must be in the sequence and fit uint16")
        if not 0 <= session_id < min(self.num_req, 1 << 16):
            raise ValueError("session_id must be in the request rows and fit uint16")
        return token_id, session_id


class PagedCacheConfig(_PagedCacheGeometry):
    """Fixed per-page K/V tensor maps for one layer; supports loads and stores."""

    def __init__(self, *, pages, context_table, kv_seq_len):
        super().__init__(pages=pages, context_table=context_table, kv_seq_len=kv_seq_len)
        descriptors = [build_tma_paged_kv(page[kv]) for page in self.pages for kv in range(2)]
        self.page_maps = torch.stack(descriptors).reshape(len(self.pages), 2, -1).to(self.pages[0].device)
        self.descriptor = runtime.build_paged_config(
            self.page_maps, context_table, self.tokens_per_page, self.kv_seq_len,
            self.num_req, self.bytes_per_token(),
        )


class PagedRetargetCacheConfig(_PagedCacheGeometry):
    """Load-only cache with a mutable K/V descriptor pair per CTA/load port.

    num_sms is the CTA capacity, indexed by blockIdx.x. Use separate configs
    for overlapping launches; sequential launches can reuse this storage.
    Pages and mappings must stay fixed while a schedule executes.
    """

    def __init__(self, *, pages, context_table, kv_seq_len, num_sms):
        self.num_sms = operator.index(num_sms)
        if not 0 < self.num_sms <= 0xFFFFFFFF:
            raise ValueError("num_sms must be positive and fit uint32")
        super().__init__(pages=pages, context_table=context_table, kv_seq_len=kv_seq_len)
        self.device = self.pages[0].device
        templates = torch.stack([build_tma_paged_kv(self.pages[0][kv]) for kv in range(2)])
        self.port_maps = templates.reshape(1, 1, 2, -1).repeat(self.num_sms, 2, 1, 1).to(self.device)
        self.page_addresses = torch.tensor(
            [[page[kv].data_ptr() for kv in range(2)] for page in self.pages],
            dtype=torch.int64, device=self.device,
        )
        self.descriptor = runtime.build_paged_retarget_config(
            self.port_maps, self.page_addresses, context_table,
            self.tokens_per_page, self.kv_seq_len, self.num_req, self.bytes_per_token(),
        )


__all__ = ["PagedCacheConfig", "PagedRetargetCacheConfig"]
