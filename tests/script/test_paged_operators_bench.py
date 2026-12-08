from types import SimpleNamespace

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
    from dae.instructions import Copy, PagedLoad1D, PagedStore1D, TmaLoad1D, TmaStore1D, Dummy
    from dae.launcher import Launcher
    from dae.paged import PagedCacheConfig
    return SimpleNamespace(
        Copy=Copy, PagedLoad1D=PagedLoad1D, PagedStore1D=PagedStore1D,
        TmaLoad1D=TmaLoad1D, TmaStore1D=TmaStore1D, Launcher=Launcher,
        PagedCacheConfig=PagedCacheConfig, Dummy=Dummy,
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
@pytest.mark.parametrize("session", [0, 1])
@pytest.mark.parametrize("token", [0, 15, 16, 31, 32, 47])
def test_warm_paged_load_diff(cuda_api, paged_cache, layer, session, token):
    cache = paged_cache.caches[layer]
    launcher = cuda_api.Launcher(1, "cuda")
    launcher.s(cuda_api.PagedLoad1D(token, session, cache), cuda_api.Dummy(1))
    
    # launch warmup
    for _ in range(5): 
        launcher.launch()
    torch.cuda.synchronize() 
    
    # benchmark 
    launcher.bench(20)
    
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
    
    
@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("session", [0, 1])
@pytest.mark.parametrize("token", [0, 15, 16, 31, 32, 47])
def test_microbench_load(cuda_api, paged_cache, layer, session, token):
    cache = paged_cache.caches[layer]
    launcher = cuda_api.Launcher(1, "cuda")
    
    for _ in range(20):
        launcher.i(cuda_api.PagedLoad1D(token, session, cache))
            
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
    
    print(
        f"layer={layer}, session={session}, token={token}: "
        f"n={all_samples.size}, "
        f"median={np.median(all_samples):.1f} ns, "
        f"p95={np.percentile(all_samples, 95):.1f} ns, "
        f"min={all_samples.min():.1f} ns"
    )
    
    