from types import SimpleNamespace

from collections import defaultdict
import pytest
import torch
import time

import numpy as np

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required"),
]

@pytest.fixture
def cuda_api():
    # Defer extension imports so CPU hosts can collect and skip the GPU tests.
    from dae.instructions import Copy, PagedLoad1D, PagedStore1D, PagedLoadRetarget1D, TmaLoad1D, TmaStore1D, Dummy
    from dae.launcher import Launcher
    from dae.paged import PagedCacheConfig, PagedRetargetCacheConfig
    return SimpleNamespace(
        Copy=Copy, PagedLoad1D=PagedLoad1D, PagedStore1D=PagedStore1D,
        TmaLoad1D=TmaLoad1D, TmaStore1D=TmaStore1D, Launcher=Launcher,
        PagedCacheConfig=PagedCacheConfig, Dummy=Dummy,
        PagedRetargetCacheConfig=PagedRetargetCacheConfig,
        PagedLoadRetarget1D=PagedLoadRetarget1D,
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

@pytest.fixture
def retargeted_paged_cache(cuda_api):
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
@pytest.mark.parametrize("session", [0, 1])
@pytest.mark.parametrize("token", [0, 15, 16, 31, 32, 47])
def test_multiple_paged_load(cuda_api, paged_cache, layer, session, token):
    """Benchmarks 20 consecutive loads. Measures include launch time and entire schedule."""
    cache = paged_cache.caches[layer]
    launcher = cuda_api.Launcher(1, "cuda")
    
    for _ in range(20):
        launcher.i(cuda_api.PagedLoad1D(token, session, cache))
    
    launcher.s(cuda_api.Dummy(20))    
    
    # launch warmup
    for _ in range(5): 
        launcher.launch()
    torch.cuda.synchronize() 
    
    # benchmark 
    launcher.bench(20)


@pytest.fixture(scope="session")
def benchmark_results():
    results = defaultdict(list)

    yield results

    print("\n========== HOT LOAD BENCHMARK ==========")

    for implementation, samples in sorted(results.items()):
        samples = np.asarray(samples)

        print(f"\n{implementation}")
        print(f"  n:      {samples.size}")
        print(f"  median: {np.median(samples):.1f} ns")
        print(f"  p95:    {np.percentile(samples, 95):.1f} ns")
        print(f"  mean:   {np.mean(samples):.1f} ns")
        print(f"  min:    {np.min(samples):.1f} ns")
        print(f"  max:    {np.max(samples):.1f} ns")

    if len(results) == 2:
        baseline = np.median(results["paged_cache"])
        retargeted = np.median(results["retargeted_paged_cache"])

        print(f"\nRetargeting speedup: {baseline / retargeted:.3f}x")


@pytest.mark.parametrize(
    "cache_fixture",
    ["paged_cache", "retargeted_paged_cache"],
)
@pytest.mark.parametrize("layer", [0])
@pytest.mark.parametrize("session", [0])
def test_largebench_load(cuda_api, request, cache_fixture, layer, session):
    """Load, copy, and store every token for the selected layer and session."""
    cache = request.getfixturevalue(cache_fixture).caches[layer]
    launcher = cuda_api.Launcher(1, "cuda")
    num_tokens = cache.kv_seq_len
    cache.validate_ids(num_tokens - 1, session)
    # Two memory instructions per token, plus final readback and termination.
    assert 2 * num_tokens + 2 <= launcher.max_insts, (
        f"Full-layer schedule needs {2 * num_tokens + 2} memory instructions; "
        f"launcher capacity is {launcher.max_insts}"
    )
    load_instruction = (
        cuda_api.PagedLoadRetarget1D
        if cache_fixture == "retargeted_paged_cache"
        else cuda_api.PagedLoad1D
    )

    outputs = torch.empty(
        (num_tokens, 2, cache.num_kv_heads, cache.head_dim),
        dtype=torch.bfloat16,
        device=cache.pages[0].device,
    )
    done = launcher.new_bar(num_tokens)

    for token, dst in enumerate(outputs):
        launcher.i(
            load_instruction(token, session, cache),
            cuda_api.Copy(1, cache.bytes_per_token()),
            cuda_api.TmaStore1D(dst).bar(done),
        )

    # Keep compute termination after every token's store completes.
    launcher.s(
        cuda_api.TmaLoad1D(outputs[-1]).bar(done),
        cuda_api.Dummy(1),
    )

    launcher.bench(20)

@pytest.mark.parametrize(
    "cache_fixture",
    ["paged_cache", "retargeted_paged_cache"],
)
@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("session", [0, 1])
@pytest.mark.parametrize("token", [0, 15, 16, 31, 32, 47])
def test_microbench_hot_load(cuda_api, request, cache_fixture, benchmark_results, layer, session, token):
    paged_cache = request.getfixturevalue(cache_fixture)
    cache = paged_cache.caches[layer]
    launcher = cuda_api.Launcher(1, "cuda")
    load_instruction = (
        cuda_api.PagedLoadRetarget1D
        if cache_fixture == "retargeted_paged_cache"
        else cuda_api.PagedLoad1D
    )
    
    for _ in range(20):
        launcher.i(load_instruction(token, session, cache))
            
    launcher.s(cuda_api.Dummy(20))
    
    for _ in range(5):
        launcher.launch()
    torch.cuda.synchronize()
    
    all_samples = [] 
    
    for _ in range(50):
        launcher.profile[:, 2:].zero_()
        launcher.launch()
        torch.cuda.synchronize() 
        
        # Shape: [blocks, load workers, samples]
        samples = launcher.profile[:, 2:].cpu().numpy().reshape(
            launcher.num_sms, 2, 63
        )
        
        samples = samples[samples > 0].astype(np.float64)
        assert samples.size == 20, "Must run with benchmarking enabled"
        all_samples.append(samples)
    
    all_samples = np.concatenate(all_samples)
    benchmark_results[cache_fixture].extend(all_samples.tolist())
    print(
        f"layer={layer}, session={session}, token={token}: "
        f"n={all_samples.size}, "
        f"median={np.median(all_samples):.1f} ns, "
        f"p95={np.percentile(all_samples, 95):.1f} ns, "
        f"min={all_samples.min():.1f} ns"
    )
