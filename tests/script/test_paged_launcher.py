"""CPU interface checks with native calls and CUDA residency replaced by fixtures.

Run: python -m pytest tests/script/test_paged_launcher.py
"""
import gc
import importlib
from pathlib import Path
import sys
import types
import weakref

import pytest
import torch


@pytest.fixture
def paged_api(monkeypatch):
    """Import real Python code against an isolated, recording native runtime."""
    package = types.ModuleType("_paged_test")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "python/dae")]
    runtime = types.ModuleType("_paged_test.runtime")
    runtime.config = types.SimpleNamespace(
        max_insts=512, num_profile_events=128, max_bars=1024,
        slot_size=8192, num_slots=24,
    )
    runtime.opcode = types.SimpleNamespace(
        OP_PAGED_LOAD_1D=(24 << 6) | 1,
        OP_PAGED_STORE_1D=(25 << 6) | 3,
    )
    calls = types.SimpleNamespace(tma=[], config=[], launch=[])

    def build_tma_desc(*args):
        calls.tma.append(args)
        return torch.zeros(128, dtype=torch.uint8)

    def build_paged_config(*args):
        calls.config.append(args)
        return torch.empty(32, dtype=torch.uint8)

    def launch_dae(*args, **kwargs):
        calls.launch.append((args, kwargs))
        return 0

    runtime.build_tma_desc = build_tma_desc
    runtime.build_paged_config = build_paged_config
    runtime.launch_dae = launch_dae
    runtime.set_smem_size = lambda *args: None
    runtime.reset_cache_policy = lambda *args: None
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    existing_modules = set(sys.modules)
    try:
        paged = importlib.import_module("_paged_test.paged")
        instructions = importlib.import_module("_paged_test.instructions")
        launcher = importlib.import_module("_paged_test.launcher")
        yield types.SimpleNamespace(
            PagedCacheConfig=paged.PagedCacheConfig,
            instructions=instructions, Launcher=launcher.Launcher, calls=calls,
        )
    finally:
        # Do not leak modules bound to this fixture's runtime into the next case.
        for name in set(sys.modules) - existing_modules:
            if name.startswith("_paged_test."):
                sys.modules.pop(name, None)


@pytest.fixture
def cache_factory(paged_api):
    def make_cache(*, shape=(2, 2, 16, 4, 128), sequence=48, mapping=None, pages=None):
        if pages is None:
            pages = [torch.empty(shape, dtype=torch.bfloat16) for _ in range(3)]
        if mapping is None:
            mapping = torch.zeros((shape[1], sequence // shape[2]), dtype=torch.int64)
        return paged_api.PagedCacheConfig(
            pages=pages, context_table=mapping, kv_seq_len=sequence,
        )
    return make_cache


def test_reuses_builder_and_preserves_region_addresses(paged_api, cache_factory):
    cache = cache_factory()
    assert len(paged_api.calls.tma) == 6
    for index, args in enumerate(paged_api.calls.tma):
        region, dims, strides, box, element_strides, swizzle, interleave = args
        page, kv = divmod(index, 2)
        assert region.data_ptr() == cache.pages[page][kv].data_ptr()
        assert dims == [128, 4, 16, 2]
        assert strides == [256, 1024, 16384]
        assert box == [128, 4, 1, 1]
        assert element_strides == [1, 1, 1, 1]
        assert (swizzle, interleave) == (0, 0)
    assert tuple(cache.page_maps.shape) == (3, 2, 128)
    assert len(paged_api.calls.config) == 1
    args = paged_api.calls.config[0]
    assert args[0] is cache.page_maps
    assert args[1] is cache.context_table
    assert args[2:] == (16, 48, 2, 2048)


@pytest.mark.parametrize("operation,opcode", [
    ("PagedLoad1D", (24 << 6) | 1), ("PagedStore1D", (25 << 6) | 3),
])
def test_instruction_encoding(paged_api, cache_factory, operation, opcode):
    cache = cache_factory()
    inst = getattr(paged_api.instructions, operation)(17, 1, cache).bar(7).port(1)
    words = inst.tensor().view(torch.uint16).tolist()
    assert words[:4] == [opcode | 16 | 32, 17, 1 | (7 << 6), 1]
    assert int.from_bytes(bytes(inst.tensor().tolist())[8:], "little") == cache.descriptor.data_ptr()
    assert inst.annotation["paged_cache"] is cache


@pytest.mark.parametrize("heads,slots", [(4, 1), (32, 2), (128, 8)])
def test_slot_rounding(paged_api, cache_factory, heads, slots):
    cache = cache_factory(shape=(2, 2, 16, heads, 128))
    assert paged_api.instructions.PagedLoad1D(0, 0, cache).num_slots == slots


@pytest.mark.parametrize("operation", ["PagedLoad1D", "PagedStore1D"])
@pytest.mark.parametrize("token,session", [(-1, 0), (48, 0), (65536, 0), (0, -1), (0, 2)])
def test_invalid_ids(paged_api, cache_factory, operation, token, session):
    cache = cache_factory()
    with pytest.raises(ValueError):
        getattr(paged_api.instructions, operation)(token, session, cache)


@pytest.mark.parametrize("operation", ["PagedLoad1D", "PagedStore1D"])
def test_noninteger_ids(paged_api, cache_factory, operation):
    cache = cache_factory()
    with pytest.raises(TypeError):
        getattr(paged_api.instructions, operation)(1.5, 0, cache)


def test_uint16_token_boundary(paged_api, cache_factory):
    cache = cache_factory(sequence=65552)
    assert paged_api.instructions.PagedLoad1D(65535, 1, cache).size == 65535
    with pytest.raises(ValueError):
        paged_api.instructions.PagedLoad1D(65536, 1, cache)


@pytest.mark.parametrize("shape", [
    (2, 2, 16, 4, 257), (2, 2, 16, 257, 128), (2, 2, 16, 4, 7),
    (2, 2, 16, 1, 8), (2, 2, 16, 256, 256), (2, 2, 0, 4, 128),
], ids=["dim-limit", "head-limit", "stride-alignment", "tile-alignment", "slot-limit", "empty-page"])
def test_invalid_geometry(cache_factory, shape):
    with pytest.raises(ValueError):
        cache_factory(shape=shape, mapping=torch.zeros((2, 3), dtype=torch.int64))


@pytest.mark.parametrize("page_id", [-1, 3])
def test_invalid_mapping(cache_factory, page_id):
    with pytest.raises(ValueError, match="mapped"):
        cache_factory(mapping=torch.full((2, 3), page_id, dtype=torch.int64))


def test_incomplete_sequence_page(cache_factory):
    with pytest.raises(ValueError):
        cache_factory(sequence=47)


def test_context_shape(cache_factory):
    with pytest.raises(ValueError):
        cache_factory(mapping=torch.zeros((1, 3), dtype=torch.int64))


def test_empty_page_list(cache_factory):
    with pytest.raises(ValueError):
        cache_factory(pages=[])


def test_page_dtype(cache_factory):
    with pytest.raises(ValueError):
        cache_factory(pages=[torch.empty((2, 2, 16, 4, 128), dtype=torch.float32)])


def test_noncontiguous_page(cache_factory):
    page = torch.empty((2, 2, 16, 128, 4), dtype=torch.bfloat16).transpose(-1, -2)
    with pytest.raises(ValueError):
        cache_factory(pages=[page])


@pytest.mark.parametrize("operation", ["PagedLoad1D", "PagedStore1D"])
def test_copied_instructions_keep_all_owners_alive(paged_api, cache_factory, operation):
    cache = cache_factory()
    refs = [weakref.ref(obj) for obj in
            (cache, cache.pages[0], cache.context_table, cache.page_maps, cache.descriptor)]
    clone = getattr(paged_api.instructions, operation)(17, 1, cache).copy()
    # Recorded calls also retain tensors; remove those incidental owners.
    paged_api.calls.config.clear()
    paged_api.calls.tma.clear()
    del cache
    gc.collect()
    assert all(ref() is not None for ref in refs)
    del clone
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_generic_launcher_signature_unchanged(paged_api, monkeypatch):
    launcher = paged_api.Launcher(1, "cpu")
    monkeypatch.setattr(launcher, "build_instructions", lambda: None)
    monkeypatch.setattr(launcher, "_select_launch_cache_window", lambda **kwargs: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: types.SimpleNamespace(cuda_stream=123))
    launcher.launch()
    assert len(paged_api.calls.launch) == 1
    args, kwargs = paged_api.calls.launch[0]
    assert len(args) == 8
    assert args[-1] == 123
    assert kwargs == {}
    assert not hasattr(launcher, "page_maps")
