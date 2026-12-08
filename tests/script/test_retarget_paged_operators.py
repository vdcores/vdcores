"""Hopper correctness checks for descriptor-retargeted paged loads.

Build first: make -B pyext DAE_COMPUTE_OPS=OP_COPY,OP_TERMINATEC paged_load_bench=0
Run: python -m pytest tests/script/test_retarget_paged_operators.py -v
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
    # Defer extension imports so CPU hosts can collect and skip GPU tests.
    from dae.instructions import (
        Copy, PagedLoadRetarget1D, PagedStore1D, TmaLoad1D, TmaStore1D,
    )
    from dae.launcher import Launcher
    from dae.paged import PagedCacheConfig, PagedRetargetCacheConfig
    return SimpleNamespace(
        Copy=Copy, PagedLoadRetarget1D=PagedLoadRetarget1D,
        PagedStore1D=PagedStore1D, TmaLoad1D=TmaLoad1D, TmaStore1D=TmaStore1D,
        Launcher=Launcher, PagedCacheConfig=PagedCacheConfig,
        PagedRetargetCacheConfig=PagedRetargetCacheConfig,
    )


@pytest.fixture
def paged_cache(cuda_api):
    """The original paged cases, with retarget descriptor capacity for two CTAs."""
    mapping = ((2, 0, 1), (1, 2, 0))
    table = torch.tensor(mapping, dtype=torch.int64, device="cuda")
    layers, caches = [], []
    for layer in range(2):
        allocations = [
            torch.empty((2, 2, 16, 4, 128), dtype=torch.bfloat16, device="cuda")
            for _ in range(3)
        ]
        pages = [allocations[index] for index in (1, 2, 0)]
        for page_id, page in enumerate(pages):
            values = torch.arange(page.numel(), device="cuda").reshape(page.shape)
            page.copy_((values % 127 + layer * 256 + page_id * 128).to(torch.bfloat16))
        layers.append(pages)
        caches.append(cuda_api.PagedRetargetCacheConfig(
            pages=pages, context_table=table, kv_seq_len=48, num_sms=2,
        ))
    return SimpleNamespace(mapping=mapping, layers=layers, caches=caches)


@pytest.mark.parametrize("layer", [0, 1])
def test_native_config_points_to_private_descriptor_pairs(paged_cache, layer):
    cache = paged_cache.caches[layer]
    packed = bytes(cache.descriptor.cpu().tolist())
    # Native struct: three pointers, five uint32 fields, four tail-padding bytes.
    assert struct.unpack("=3Q5I4x", packed) == (
        cache.port_maps.data_ptr(), cache.page_addresses.data_ptr(),
        cache.context_table.data_ptr(), 16, 48, 2, 2048, 2,
    )
    assert tuple(cache.port_maps.shape) == (2, 2, 2, 128)
    assert cache.port_maps.dtype == torch.uint8
    assert cache.port_maps.is_contiguous()
    assert cache.page_addresses.tolist() == [
        [page[kv].data_ptr() for kv in range(2)] for page in paged_cache.layers[layer]
    ]
    pairs = [cache.port_maps[cta, port] for cta in range(2) for port in range(2)]
    assert len({pair.data_ptr() for pair in pairs}) == 4
    assert all(pair.data_ptr() % 128 == 0 for pair in pairs)
    assert all(torch.equal(pair, pairs[0]) for pair in pairs)


@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("session", [0, 1])
@pytest.mark.parametrize("token", [0, 15, 16, 31, 32, 47])
@pytest.mark.parametrize("port", [0, 1])
def test_loads_at_page_boundaries_and_across_layers(
    cuda_api, paged_cache, layer, session, token, port,
):
    cache = paged_cache.caches[layer]
    page_id = paged_cache.mapping[session][token // 16]
    expected = paged_cache.layers[layer][page_id][:, session, token % 16].contiguous()
    actual = torch.zeros_like(expected)
    launcher = cuda_api.Launcher(1, "cuda")
    done = launcher.new_bar(1)
    launcher.s(
        cuda_api.PagedLoadRetarget1D(token, session, cache).port(port),
        cuda_api.Copy(1, cache.bytes_per_token()),
        cuda_api.TmaStore1D(actual).bar(done),
    )
    launcher.launch()
    torch.cuda.synchronize()
    assert torch.equal(expected, actual)
    assert launcher.bars.view(torch.int32)[done].item() == 0


def test_descriptor_reuse_across_pages_ports_ctas_and_launches(cuda_api, paged_cache):
    """Repatch each private pair repeatedly, with different pages on each CTA."""
    num_ctas, steps = 2, 12
    tokens = (0, 16, 32, 15, 31, 47)
    specs = [
        [((step // 2) % 2, (step // 3 + cta) % 2,
          tokens[(step + cta * 2) % len(tokens)]) for step in range(steps)]
        for cta in range(num_ctas)
    ]
    actual = torch.empty((num_ctas, steps, 2, 4, 128), dtype=torch.bfloat16, device="cuda")
    expected = torch.empty_like(actual)
    for cta in range(num_ctas):
        for step, (layer, session, token) in enumerate(specs[cta]):
            page_id = paged_cache.mapping[session][token // 16]
            expected[cta, step].copy_(paged_cache.layers[layer][page_id][:, session, token % 16])

    launcher = cuda_api.Launcher(num_ctas, "cuda")
    done = launcher.new_bar(num_ctas * steps)
    for step in range(steps):
        def load(cta, step=step):
            layer, session, token = specs[cta][step]
            return cuda_api.PagedLoadRetarget1D(
                token, session, paged_cache.caches[layer],
            ).port(step % 2)

        launcher.i(
            load,
            cuda_api.Copy(1, paged_cache.caches[0].bytes_per_token()),
            lambda cta, step=step: cuda_api.TmaStore1D(actual[cta, step]).bar(done),
        )
    launcher.s()

    for _ in range(2):
        actual.fill_(float("nan"))
        launcher.launch()
        torch.cuda.synchronize()
        assert torch.equal(expected, actual)
        assert launcher.bars.view(torch.int32)[done].item() == 0


@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("session", [0, 1])
@pytest.mark.parametrize("token", [0, 15, 16, 31, 32, 47])
def test_existing_store_then_retarget_load(cuda_api, paged_cache, layer, session, token):
    """Stores retain their original config; retarget loads see ordered updates."""
    cache = paged_cache.caches[layer]
    store_cache = cuda_api.PagedCacheConfig(
        pages=paged_cache.layers[layer], context_table=cache.context_table, kv_seq_len=48,
    )
    expected_pool = [[page.clone() for page in pages] for pages in paged_cache.layers]
    payload = torch.rand((2, 4, 128), dtype=torch.bfloat16, device="cuda")
    actual = torch.zeros_like(payload)
    page_id = paged_cache.mapping[session][token // 16]
    expected_pool[layer][page_id][:, session, token % 16] = payload
    launcher = cuda_api.Launcher(1, "cuda")
    stored = launcher.new_bar(1)
    done = launcher.new_bar(1)
    launcher.s(
        cuda_api.TmaLoad1D(payload),
        cuda_api.Copy(1, cache.bytes_per_token()),
        cuda_api.PagedStore1D(token, session, store_cache).bar(stored),
        cuda_api.PagedLoadRetarget1D(token, session, cache).port(session).bar(stored),
        cuda_api.Copy(1, cache.bytes_per_token()),
        cuda_api.TmaStore1D(actual).bar(done),
    )
    launcher.launch()
    torch.cuda.synchronize()
    assert torch.equal(payload, actual)
    assert launcher.bars.view(torch.int32)[stored].item() == 0
    assert launcher.bars.view(torch.int32)[done].item() == 0
    for layer_id, (actual_pages, expected_pages) in enumerate(zip(paged_cache.layers, expected_pool)):
        for physical_page, (actual_page, expected_page) in enumerate(zip(actual_pages, expected_pages)):
            assert torch.equal(expected_page, actual_page), f"layer={layer_id}, page={physical_page}"
