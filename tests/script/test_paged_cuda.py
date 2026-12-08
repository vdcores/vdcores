"""Hopper correctness checks for per-page K/V tensor maps.

Build first: make pyext DAE_COMPUTE_OPS=OP_COPY,OP_TERMINATEC
Run: python -m pytest tests/script/test_paged_cuda.py
"""
import struct
from types import SimpleNamespace

import pytest
import torch


pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required"),
]


@pytest.fixture
def cuda_api():
    # Defer extension imports so CPU hosts can collect and skip the GPU tests.
    from dae.instructions import Copy, PagedLoad1D, PagedStore1D, TmaLoad1D, TmaStore1D
    from dae.launcher import Launcher
    from dae.paged import PagedCacheConfig
    return SimpleNamespace(
        Copy=Copy, PagedLoad1D=PagedLoad1D, PagedStore1D=PagedStore1D,
        TmaLoad1D=TmaLoad1D, TmaStore1D=TmaStore1D, Launcher=Launcher,
        PagedCacheConfig=PagedCacheConfig,
    )


@pytest.fixture
def paged_cache(cuda_api):
    """Fresh mutable pages for each case, with shared mappings across layers."""
    mapping = ((2, 0, 1), (1, 2, 0))
    table = torch.tensor(mapping, dtype=torch.int64, device="cuda")
    layers, caches = [], []
    for layer in range(2):
        # allocates the pages for this layer
        # [k/v, request, sequence, head, dim]
        allocations = [torch.empty((2, 2, 16, 4, 128), dtype=torch.bfloat16,
                                   device="cuda") for _ in range(3)]
        # reorders the pages
        pages = [allocations[index] for index in (1, 2, 0)]
        for page_id, page in enumerate(pages):
            values = torch.arange(page.numel(), device="cuda").reshape(page.shape)
            page.copy_((values % 127 + layer * 256 + page_id * 128).to(torch.bfloat16))
        layers.append(pages)
        caches.append(cuda_api.PagedCacheConfig(pages=pages, context_table=table, kv_seq_len=48))
    return SimpleNamespace(mapping=mapping, layers=layers, caches=caches)


@pytest.mark.parametrize("layer", [0, 1])
def test_native_config_points_to_descriptor_pairs(paged_cache, layer):
    cache = paged_cache.caches[layer]
    packed = bytes(cache.descriptor.cpu().tolist())
    assert struct.unpack("=2Q4I", packed) == (
        cache.page_maps.data_ptr(), cache.context_table.data_ptr(), 16, 48, 2, 2048,
    )
    assert tuple(cache.page_maps.shape) == (3, 2, 128)


@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("session", [0, 1])
@pytest.mark.parametrize("token", [0, 15, 16, 31, 32, 47])
def test_loads_at_page_boundaries_and_across_layers(cuda_api, paged_cache, layer, session, token):
    cache = paged_cache.caches[layer]
    page_id = paged_cache.mapping[session][token // 16]
    expected = paged_cache.layers[layer][page_id][:, session, token % 16].contiguous()
    actual = torch.zeros_like(expected)
    launcher = cuda_api.Launcher(1, "cuda")
    done = launcher.new_bar(1)
    # what is port()???
    launcher.s(cuda_api.PagedLoad1D(token, session, cache).port(session),
               cuda_api.Copy(1, cache.bytes_per_token()),
               cuda_api.TmaStore1D(actual).bar(done))
    launcher.launch()
    torch.cuda.synchronize()
    assert torch.equal(expected, actual)
    assert launcher.bars.view(torch.int32)[done].item() == 0


@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("session", [0, 1])
@pytest.mark.parametrize("token", [0, 15, 16, 31, 32, 47])
def test_stores_only_change_selected_kv_tile(cuda_api, paged_cache, layer, session, token):
    cache = paged_cache.caches[layer]
    expected_pool = [[page.clone() for page in pages] for pages in paged_cache.layers]
    payload = torch.rand((2, 4, 128), dtype=torch.bfloat16, device="cuda")
    page_id = paged_cache.mapping[session][token // 16]
    expected_pool[layer][page_id][:, session, token % 16] = payload
    launcher = cuda_api.Launcher(1, "cuda")
    done = launcher.new_bar(1)
    launcher.s(cuda_api.TmaLoad1D(payload), cuda_api.Copy(1, cache.bytes_per_token()),
               cuda_api.PagedStore1D(token, session, cache).bar(done))
    launcher.launch()
    torch.cuda.synchronize()
    assert launcher.bars.view(torch.int32)[done].item() == 0
    for layer_id, (actual_pages, expected_pages) in enumerate(zip(paged_cache.layers, expected_pool)):
        for physical_page, (actual, expected) in enumerate(zip(actual_pages, expected_pages)):
            assert torch.equal(expected, actual), f"layer={layer_id}, page={physical_page}"
