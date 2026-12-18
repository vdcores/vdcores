# M3: load only what one TP=2 rank owns of Llama 3.1 70B, straight from the
# safetensors checkpoint, never building the full model.
#
# Each rank gets:
#   full copies   embeddings, LM head, all norms, all attention weights (q/k/v/o)
#   its half      MLP gate/up (rows) and down (columns): 14336 of 28672
#
# Tensors are read one at a time from the memory-mapped checkpoint files, so
# only one weight's slice is ever in host memory, and the copy is dropped as
# soon as it's on the GPU.
#
#   python m3_load_70b.py --rank 0 --layers 2 --verify   quick check, ~6 GB
#   python m3_load_70b.py --rank 0 --layers 40           half the model, ~44 GB
#   python m3_load_70b.py --rank 1                       all 80 layers (needs ~85 GB)
#
# Prints memory after each stage and writes m3_memory_rank<r>.csv.
# Only the checkpoint files the requested layers live in are downloaded.
import argparse
import csv
import json
import os
import resource
import sys
import time
from types import SimpleNamespace

import torch
from safetensors import safe_open

MODEL_NAME = "meta-llama/Llama-3.1-70B-Instruct"
HIDDEN = 8192
KV_WIDTH = 1024                     # 8 KV heads x 128
INTERMEDIATE = 28672                # full; each rank owns half
SHARD = INTERMEDIATE // 2           # 14336, matches INTERMEDIATE in sched_70b.py
NUM_LAYERS = 80
TP = 2
LM_HEAD_ROWS = 8192 * 8 * 2         # sched_70b.py pads the LM head to logits_slice * logits_epoch
GB = 1e9

def expected_bytes(num_layers, vocab):
    # BF16 bytes one rank should hold after loading num_layers layers.
    attn = HIDDEN * HIDDEN * 2 + KV_WIDTH * HIDDEN * 2
    norms = 2 * HIDDEN
    mlp = 3 * SHARD * HIDDEN
    per_layer = attn + norms + mlp
    return 2 * (num_layers * per_layer + vocab * HIDDEN + LM_HEAD_ROWS *  HIDDEN + HIDDEN)


def full_model_bytes(vocab):
    # BF16 bytes of the whole 70B model (both MLP halves, embed + LM head)
    per_layer = HIDDEN * HIDDEN * 2 + KV_WIDTH * HIDDEN * 2 + 2 * HIDDEN + 3 * INTERMEDIATE * HIDDEN
    return 2 * (NUM_LAYERS * per_layer + 2 * vocab * HIDDEN + HIDDEN)


# ---------------------------------------------------------------------------
# Which tensors, and which part of each, this rank needs
# ---------------------------------------------------------------------------

def layer_names(i):
    p = f"model.layers.{i}."
    return {
        "input_norm": p + "input_layernorm.weight",
        "post_norm": p + "post_attention_layernorm.weight",
        "q": p + "self_attn.q_proj.weight",
        "k": p + "self_attn.k_proj.weight",
        "v": p + "self_attn.v_proj.weight",
        "o": p + "self_attn.o_proj.weight",
        "gate": p + "mlp.gate_proj.weight",
        "up": p + "mlp.up_proj.weight",
        "down": p + "mlp.down_proj.weight",
    }


GLOBAL_NAMES = {
    "embed": "model.embed_tokens.weight",
    "norm": "model.norm.weight",
    "lm_head": "lm_head.weight",
}


def shard_range(rank):
    start = rank * SHARD
    return start, start + SHARD


def read_slice(handle, name, key, rank):
    """Read only the part of `name` that this rank owns. Returns a CPU tensor."""
    sl = handle.get_slice(name)
    start, end = shard_range(rank)
    if key in ("gate", "up"):
        return sl[start:end, :]          # rows of the intermediate dim
    if key == "down":
        return sl[:, start:end]          # columns of the intermediate dim
    return sl[:]                         # replicated: the whole tensor


# ---------------------------------------------------------------------------
# Checkpoint files
# ---------------------------------------------------------------------------

def resolve_checkpoint(ckpt_dir, hf_cache_dir, needed_names):
    """Return {tensor name: local file path}, downloading only the files needed."""
    index_name = "model.safetensors.index.json"
    if ckpt_dir:
        index_path = os.path.join(ckpt_dir, index_name)
        fetch = lambda fname: os.path.join(ckpt_dir, fname)
    else:
        from huggingface_hub import hf_hub_download
        token = os.environ.get("HF_TOKEN")
        fetch = lambda fname: hf_hub_download(MODEL_NAME, fname, cache_dir=hf_cache_dir, token=token)
        index_path = fetch(index_name)

    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]

    missing = [n for n in needed_names if n not in weight_map]
    if missing:
        sys.exit(f"checkpoint index has no entry for: {missing[:5]}")

    files = sorted({weight_map[n] for n in needed_names})
    print(f"[m3] {len(files)} checkpoint file(s) needed")
    local = {fname: fetch(fname) for fname in files}
    return {n: local[weight_map[n]] for n in needed_names}


class Handles:
    """Keeps at most a couple of checkpoint files open (memory-mapped) at once."""

    def __init__(self, keep=2):
        self.keep = keep
        self.open = {}      # path -> handle, in open order

    def get(self, path):
        if path not in self.open:
            if len(self.open) >= self.keep:
                oldest = next(iter(self.open))
                del self.open[oldest]          # drops the mmap
            self.open[path] = safe_open(path, framework="pt", device="cpu")
        return self.open[path]

    def close(self):
        self.open.clear()


# ---------------------------------------------------------------------------
# Memory reporting
# ---------------------------------------------------------------------------

def host_mem():
    """(anonymous RSS, file-backed RSS, peak RSS) in bytes. File-backed is
    mostly mmap'd checkpoint pages the kernel can drop; anonymous is real
    host allocations."""
    anon = filed = 0
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("RssAnon:"):
                    anon = int(line.split()[1]) * 1024
                elif line.startswith("RssFile:"):
                    filed = int(line.split()[1]) * 1024
    except OSError:
        pass
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = peak * 1024 if sys.platform.startswith("linux") else peak   # macOS reports bytes
    return anon, filed, peak


class Reporter:
    def __init__(self, device, csv_path):
        self.device = device
        self.csv_path = csv_path
        self.rows = []
        self.t0 = time.time()
        self.weight_bytes = 0
        self.peak_anon = 0

    def stage(self, name, layers_loaded):
        anon, filed, peak = host_mem()
        self.peak_anon = max(self.peak_anon, anon)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            gpu_used = torch.cuda.memory_allocated(self.device)
            gpu_peak = torch.cuda.max_memory_allocated(self.device)
        else:
            gpu_used = gpu_peak = 0
        row = {
            "stage": name,
            "layers_loaded": layers_loaded,
            "seconds": round(time.time() - self.t0, 2),
            "weights_gb": round(self.weight_bytes / GB, 4),
            "gpu_used_gb": round(gpu_used / GB, 4),
            "gpu_peak_gb": round(gpu_peak / GB, 4),
            "host_anon_gb": round(anon / GB, 4),
            "host_file_gb": round(filed / GB, 4),
            "host_peak_rss_gb": round(peak / GB, 4),
        }
        self.rows.append(row)
        print(f"[m3] {name:<14} weights {row['weights_gb']:8.2f} GB | "
              f"gpu {row['gpu_used_gb']:8.2f} (peak {row['gpu_peak_gb']:8.2f}) | "
              f"host anon {row['host_anon_gb']:6.2f} file {row['host_file_gb']:6.2f} | "
              f"{row['seconds']:7.1f}s")

    def save(self):
        with open(self.csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0].keys()))
            w.writeheader()
            w.writerows(self.rows)
        print(f"[m3] wrote {self.csv_path}")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def to_device(t, device, rep):
    out = t.to(device=device, dtype=torch.bfloat16).contiguous()
    rep.weight_bytes += out.numel() * out.element_size()
    return out


def load_rank(rank, num_layers, device, ckpt_dir=None, hf_cache_dir=None, csv_path=None,
              report_every=1):
    """Load rank `rank`'s weights for the first `num_layers` layers.

    Returns (weights, reporter). weights has .embed, .lm_head (padded to
    LM_HEAD_ROWS), .norm, .vocab and .layers (a list of dicts keyed like
    layer_names()). Nothing else of the model is ever built.
    """
    assert 0 <= rank < TP
    assert 1 <= num_layers <= NUM_LAYERS
    needed = list(GLOBAL_NAMES.values())
    for i in range(num_layers):
        needed += list(layer_names(i).values())
    paths = resolve_checkpoint(ckpt_dir, hf_cache_dir, needed)

    rep = Reporter(device, csv_path or f"m3_memory_rank{rank}.csv")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rep.stage("start", 0)

    handles = Handles()
    w = SimpleNamespace(layers=[])

    # embeddings, final norm, LM head (replicated)
    h = handles.get(paths[GLOBAL_NAMES["embed"]])
    w.embed = to_device(h.get_slice(GLOBAL_NAMES["embed"])[:], device, rep)
    w.vocab = w.embed.shape[0]
    h = handles.get(paths[GLOBAL_NAMES["norm"]])
    w.norm = to_device(h.get_slice(GLOBAL_NAMES["norm"])[:], device, rep)

    # Allocate the LM head at its padded size up front and copy the real rows
    # in, instead of loading then resize_()-ing (which briefly holds two copies).
    h = handles.get(paths[GLOBAL_NAMES["lm_head"]])
    lm_sl = h.get_slice(GLOBAL_NAMES["lm_head"])
    vocab = lm_sl.get_shape()[0]
    assert vocab <= LM_HEAD_ROWS
    w.lm_head = torch.zeros(LM_HEAD_ROWS, HIDDEN, dtype=torch.bfloat16, device=device)
    w.lm_head[:vocab].copy_(lm_sl[:])
    rep.weight_bytes += w.lm_head.numel() * w.lm_head.element_size()
    rep.stage("embed+lm_head", 0)

    for i in range(num_layers):
        layer = {}
        for key, name in layer_names(i).items():
            cpu_t = read_slice(handles.get(paths[name]), name, key, rank)
            layer[key] = to_device(cpu_t, device, rep)
            del cpu_t                    # host copy gone as soon as it's on the GPU
        w.layers.append(layer)
        if (i + 1) % report_every == 0 or i + 1 == num_layers:
            rep.stage(f"layer {i}", i + 1)

    handles.close()
    rep.stage("done", num_layers)
    return w, rep, paths


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def shape_check(w, num_layers):
    assert tuple(w.embed.shape) == (w.vocab, HIDDEN)
    assert tuple(w.lm_head.shape) == (LM_HEAD_ROWS, HIDDEN)
    expect = {"input_norm": (HIDDEN,), "post_norm": (HIDDEN,),
              "q": (HIDDEN, HIDDEN), "k": (KV_WIDTH, HIDDEN), "v": (KV_WIDTH, HIDDEN),
              "o": (HIDDEN, HIDDEN), "gate": (SHARD, HIDDEN), "up": (SHARD, HIDDEN),
              "down": (HIDDEN, SHARD)}
    assert len(w.layers) == num_layers
    for i, layer in enumerate(w.layers):
        for k, shape in expect.items():
            assert tuple(layer[k].shape) == shape, f"layer {i} {k}: {tuple(layer[k].shape)} != {shape}"


def verify(w, rank, paths, num_layers):
    """Compare loaded tensors with the checkpoint, and check that this rank's
    MLP half and the other rank's half put back together give the full weight."""
    other = 1 - rank
    check_layers = sorted({0, num_layers - 1})
    for i in check_layers:
        names = layer_names(i)
        for key in ("q", "k", "v", "o", "input_norm", "post_norm"):
            with safe_open(paths[names[key]], framework="pt", device="cpu") as f:
                ref = f.get_tensor(names[key])
            assert torch.equal(w.layers[i][key].cpu(), ref), f"layer {i} {key} mismatch"
        for key in ("gate", "up", "down"):
            with safe_open(paths[names[key]], framework="pt", device="cpu") as f:
                full = f.get_tensor(names[key])
                mine = w.layers[i][key].cpu()
                theirs = read_slice(f, names[key], key, other)
            dim = 1 if key == "down" else 0
            halves = [mine, theirs] if rank == 0 else [theirs, mine]
            assert torch.equal(torch.cat(halves, dim=dim), full), f"layer {i} {key}: halves don't rebuild full"
            del full
        print(f"[m3] verify layer {i}: attention/norms match checkpoint, MLP halves rebuild the full weight")
    with safe_open(paths[GLOBAL_NAMES["lm_head"]], framework="pt", device="cpu") as f:
        ref = f.get_tensor(GLOBAL_NAMES["lm_head"])
    assert torch.equal(w.lm_head[:w.vocab].cpu(), ref), "lm_head mismatch"
    assert not w.lm_head[w.vocab:].any(), "lm_head padding not zero"
    print("[m3] verify lm_head: real rows match, padding is zero")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--layers", type=int, default=NUM_LAYERS)
    ap.add_argument("--ckpt-dir", default=None,
                    help="local folder with model.safetensors.index.json (skips the HF download)")
    ap.add_argument("--hf-cache-dir", default="/tmp/huggingface_cache")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device)
    w, rep, paths = load_rank(args.rank, args.layers, device, args.ckpt_dir,
                              args.hf_cache_dir, args.csv)
    rep.save()

    shape_check(w, args.layers)
    exp = expected_bytes(args.layers, w.vocab)
    full = full_model_bytes(w.vocab)
    assert rep.weight_bytes == exp, f"loaded {rep.weight_bytes} bytes, expected {exp}"

    print(f"[m3] rank {args.rank}, {args.layers} layers: {rep.weight_bytes / GB:.2f} GB loaded "
          f"(matches expected); full model is {full / GB:.1f} GB")
    print(f"[m3] all 80 layers for one rank would be {expected_bytes(NUM_LAYERS, w.vocab) / GB:.1f} GB")
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device)
        print(f"[m3] GPU peak {peak / GB:.2f} GB = {100 * peak / full:.1f}% of full model")
    print(f"[m3] host peak anon {rep.peak_anon / GB:.2f} GB (sampled per stage), "
          f"peak RSS incl. mmap'd checkpoint pages {rep.rows[-1]['host_peak_rss_gb']:.2f} GB")

    if args.verify:
        verify(w, args.rank, paths, args.layers)
    print("[m3] OK")


if __name__ == "__main__":
    main()