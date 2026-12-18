# M4: the tensor-parallel MLP of one real Llama 3.1 70B layer on two GPUs,
# using the M3 sharded loader, checked against PyTorch.
#
#   output = (silu(x @ gate.T) * (x @ up.T)) @ down.T
#
# Each GPU holds half of gate/up (rows) and down (columns): 14336 of 28672.
# GPU 0 sends its partial output to GPU 1 with an NVSHMEM PUT, and GPU 1 waits
# for it and adds its own partial.
#
# One GPU, no exchange (both halves run in turn). Run this first:
#   python app/python/llama3/m4_mlp_70b.py --single-gpu
# Two GPUs, with the exchange:
#   mpirun -np 2 python app/python/llama3/m4_mlp_70b.py
#
# The input is 64 real token embeddings, normalized with this layer's
# post-attention norm. Attention is skipped, so it has the right shape but is
# not exactly what the MLP would see inside the full model.
import argparse
import time
import traceback

import torch
import torch.nn.functional as F
from safetensors import safe_open

from dae.instructions import (Gemm_M64N64K64, NvshmemPut, NvshmemWait,
                              TerminateC, TerminateM, TmaTensor)
from dae.launcher import Launcher
from dae.schedule import Schedule
from dae.tma_utils import Major

from m3_load_70b import GB, HIDDEN, INTERMEDIATE, SHARD, layer_names, load_rank

Atom = Gemm_M64N64K64
TILE = 64                  # the GEMM works on 64 x 64 x 64 tiles
M = TILE                   # 64 token positions = one output-row tile
NUM_SMS = 128
DTYPE = torch.bfloat16
TOLERANCE = 1.5            # percent, the same cutoff tensor_diff uses


# ---------------------------------------------------------------------------
# GEMM: C = A @ B.T
# ---------------------------------------------------------------------------

class TiledGemm(Schedule):
    """One output tile (64 x 64) per SM.

    multi_gpu_tp_mlp.py gives each SM several output tiles per launch. That
    doesn't fit here: one tile needs 2 loads per 64 of K, which is 448 loads
    for down_proj (K = 14336), and an SM holds 512 instructions. M is only one
    tile here, so the N tiles are what get spread over the SMs.
    """

    def __init__(self, tmas, first_tile, n_tiles, k_folds):
        super().__init__()
        self.tmas = tmas
        self.first_tile = first_tile
        self.n_tiles = n_tiles
        self.k_folds = k_folds

    def schedule(self, sm):
        if sm < 0 or sm >= self.n_tiles:
            return []
        loadA, loadB, reduceC = self.tmas
        n = (self.first_tile + sm) * TILE
        insts = [Atom(self.k_folds)]
        for fold in range(self.k_folds):
            insts.append(loadB.cord(n, fold * TILE))     # the kernel expects B, then A
            insts.append(loadA.cord(0, fold * TILE))
        insts.append(reduceC.cord(0, n))
        return insts


def gemm(A, B, C, device):
    """C += A @ B.T on VDCores. A: (M, K), B: (N, K), C: (M, N), C starts at zero."""
    (m, K), (N, _) = A.shape, B.shape
    assert m == M and B.shape[1] == K and tuple(C.shape) == (M, N)
    assert K % TILE == 0 and N % TILE == 0
    total = N // TILE
    for first in range(0, total, NUM_SMS):
        dae = Launcher(NUM_SMS, device=device)
        loadA = TmaTensor(dae, A).wgmma_load(TILE, TILE, Major.K)
        loadB = TmaTensor(dae, B).wgmma_load(TILE, TILE, Major.K)
        reduceC = TmaTensor(dae, C).wgmma("reduce", TILE, TILE, Major.K)
        sched = TiledGemm((loadA, loadB, reduceC), first, min(NUM_SMS, total - first), K // TILE)
        dae.s(sched.place(NUM_SMS))
        dae.launch()
        torch.cuda.synchronize(device)


# ---------------------------------------------------------------------------
# One GPU's half of the MLP
# ---------------------------------------------------------------------------

def mlp_half(x, layer, partial, device):
    """Write this shard's full-width partial output into `partial` (zeroed)."""
    gate_out = torch.zeros(M, SHARD, dtype=DTYPE, device=device)
    up_out = torch.zeros(M, SHARD, dtype=DTYPE, device=device)
    gemm(x, layer["gate"], gate_out, device)
    gemm(x, layer["up"], up_out, device)
    hidden = (F.silu(gate_out) * up_out).contiguous()    # activation runs in PyTorch
    gemm(hidden, layer["down"], partial, device)
    return hidden


def make_input(w, layer, device):
    """64 real token embeddings through the layer's post-attention RMSNorm."""
    ids = torch.arange(M, device=device) * 1000 + 1000
    h = w.embed[ids].float()
    h = h / torch.sqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)
    return (h * layer["post_norm"].float()).to(DTYPE).contiguous()


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def diff_pct(ref, got):
    """Mean absolute difference as a percent of the reference (as tensor_diff)."""
    ref, got = ref.float(), got.float()
    return ((ref - got).abs().mean() / ref.abs().mean() * 100).item()


def full_weights(paths, layer_id, device):
    """The unsplit gate/up/down, read straight from the checkpoint so that the
    reference doesn't depend on our sharding."""
    out = {}
    for key in ("gate", "up", "down"):
        name = layer_names(layer_id)[key]
        with safe_open(paths[name], framework="pt", device="cpu") as f:
            out[key] = f.get_tensor(name).to(device=device, dtype=DTYPE)
    assert tuple(out["gate"].shape) == (INTERMEDIATE, HIDDEN)
    assert tuple(out["down"].shape) == (HIDDEN, INTERMEDIATE)
    return out


def check_hidden(tag, x, full, hidden, rank):
    rows = slice(rank * SHARD, (rank + 1) * SHARD)
    ref = F.silu(x @ full["gate"][rows].T) * (x @ full["up"][rows].T)
    print(f"{tag} shard {rank} gate/up/silu vs PyTorch: {diff_pct(ref, hidden):.4f} %", flush=True)


def check_output(tag, x, full, res, one_half):
    ref = (F.silu(x @ full["gate"].T) * (x @ full["up"].T)) @ full["down"].T
    err = diff_pct(ref, res)
    without = diff_pct(ref, one_half)
    ok = bool(torch.isfinite(res).all()) and err < TOLERANCE
    print(f"{tag} full MLP output {tuple(res.shape)} vs PyTorch: {err:.4f} % "
          f"(limit {TOLERANCE} %)", flush=True)
    print(f"{tag} for contrast, without the other half:  {without:.4f} %", flush=True)
    print(f"{tag} {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def load(rank, device, args):
    w, rep, paths = load_rank(rank, args.layer + 1, device, args.ckpt_dir, args.hf_cache_dir,
                              csv_path=f"m4_memory_rank{rank}.csv")
    return w, rep, paths


def report_memory(tag, rep, device):
    """Save the CSV before the reference loads the full weights, which would
    otherwise be counted."""
    rep.stage("after MLP", rep.rows[-1]["layers_loaded"])
    rep.save()
    row = rep.rows[-1]
    print(f"{tag} memory: {row['weights_gb']:.2f} GB weights, "
          f"{row['gpu_peak_gb']:.2f} GB peak on {torch.cuda.get_device_name(device)}", flush=True)


def run_single(args):
    """Both halves in turn on one GPU, added locally. No NVSHMEM."""
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    partials, hiddens = [], []
    for rank in (0, 1):
        w, _, paths = load(rank, device, args)
        layer = w.layers[args.layer]
        x = make_input(w, layer, device)
        partial = torch.zeros(M, HIDDEN, dtype=DTYPE, device=device)
        hiddens.append(mlp_half(x, layer, partial, device))
        partials.append(partial)
        del w, layer
        torch.cuda.empty_cache()
    res = partials[0] + partials[1]
    full = full_weights(paths, args.layer, device)
    for rank in (0, 1):
        check_hidden("[single]", x, full, hiddens[rank], rank)
    return check_output("[single]", x, full, res, partials[1])


def run_two_gpus(args):
    import dae.nvshmem as nvshmem

    rt = nvshmem.init(symmetric_size="512M")
    if rt.num_pes != 2:
        raise RuntimeError(f"needs exactly 2 processes, got {rt.num_pes} (mpirun -np 2)")
    rank, device = rt.pe, torch.device("cuda", rt.device)
    torch.cuda.set_device(device)
    tag = f"[GPU {rank}]"

    w, rep, paths = load(rank, device, args)
    layer = w.layers[args.layer]
    x = make_input(w, layer, device)

    # Symmetric memory: every PE must allocate these in the same order.
    signals = nvshmem.init_signal_space(1)
    exchange = nvshmem.zeros(M, HIDDEN, dtype=DTYPE)     # GPU 0 writes here, GPU 1 receives here
    own = exchange if rank == 0 else torch.zeros(M, HIDDEN, dtype=DTYPE, device=device)

    nvshmem.barrier()
    start = time.perf_counter()
    hidden = mlp_half(x, layer, own, device)
    nvshmem.barrier()                                    # GPU 0's partial is complete

    comm = Launcher(num_sms=1, device=device, signal_array=signals)
    if rank == 0:
        comm.s(NvshmemPut(address=exchange.data_ptr(), nbytes=exchange.nbytes,
                          target_pe=1, signal_id=0))
    else:
        comm.s(NvshmemWait(signal_id=0))
    comm.launch()
    torch.cuda.synchronize(device)

    res = exchange + own if rank == 1 else None
    torch.cuda.synchronize(device)
    if rank == 1:
        print(f"{tag} layer {args.layer} TP MLP ran in {time.perf_counter() - start:.2f} s "
              "(includes schedule building, not a benchmark)", flush=True)
    report_memory(tag, rep, device)
    nvshmem.barrier()

    full = full_weights(paths, args.layer, device)
    check_hidden(tag, x, full, hidden, rank)
    nvshmem.barrier()
    ok = check_output(tag, x, full, res, own) if rank == 1 else True
    nvshmem.barrier()
    del signals, exchange, own                           # finalize() frees symmetric memory
    nvshmem.finalize()
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single-gpu", action="store_true", help="run both halves on one GPU, no exchange")
    ap.add_argument("--layer", type=int, default=0, help="layer to run (also loads the ones before it)")
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--hf-cache-dir", default="/tmp/huggingface_cache")
    args = ap.parse_args()

    if args.single_gpu:
        raise SystemExit(0 if run_single(args) else 1)
    try:
        ok = run_two_gpus(args)
    except Exception:
        # Stop both processes. Otherwise the other GPU waits forever.
        traceback.print_exc()
        from mpi4py import MPI
        MPI.COMM_WORLD.Abort(1)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
